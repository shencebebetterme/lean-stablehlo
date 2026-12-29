"""Offline dynamic-window proof, refusal, byte binding and typed intervention checks."""

from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "examples/window"
sys.path.insert(0, str(ROOT / "tools"))
from check_window import certificate, parse, replay  # noqa: E402
from window_ir import template  # noqa: E402

CASES = {"wrapped": 0, "saturated": 0, "omitted": 1}


def data(name="wrapped"):
    return json.loads((FIX / f"{name}.json").read_bytes())


def encoded(obj):
    return json.dumps(obj).encode()


class Windows(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.temp = Path(tmp.name)

    def invoke(self, status, *args, diagnostic=None):
        proc = subprocess.run([sys.executable, "-S", "tools/check_window.py", *args],
                              cwd=ROOT, text=True, capture_output=True)
        self.assertEqual(proc.returncode, status, proc.stdout + proc.stderr)
        if status == 2:
            self.assertEqual(proc.stdout, "")
            self.assertTrue(proc.stderr)
            self.assertNotIn("Traceback", proc.stderr)
            if diagnostic:
                self.assertIn(diagnostic, proc.stderr)
            return
        self.assertEqual(proc.stderr, "")
        return json.loads(proc.stdout)

    def test_issued_relocated_signed_and_bound(self):
        for name, code in CASES.items():
            request, proof = FIX / f"{name}.json", FIX / f"{name}.lean"
            moved, new = self.temp / "moved.json", self.temp / f"{name}.lean"
            moved.write_bytes(request.read_bytes())
            issued = self.invoke(code, request, "--write", new)
            self.assertEqual(new.read_bytes(), proof.read_bytes())
            self.assertEqual(self.invoke(code, moved, "--verify", new), issued)
            self.assertEqual(issued["input_sha256"], sha256(request.read_bytes()).hexdigest())
            self.assertEqual(issued["accepted"], code == 0)
            self.assertEqual(issued["word_mismatches"], 0)
            self.assertEqual(issued["origin_mismatches"], 18 if code else 0)
            self.assertEqual(issued["start_tuples"], 3240 if name == "saturated" else 4320)
            if code:
                self.assertEqual(self.invoke(1, request), issued)
                self.assertEqual(issued["detail"]["expected"], 2)
                self.assertEqual(issued["detail"]["actual"], 20)
                self.assertEqual(issued["detail"]["index"], [0, 2])
            moved.write_bytes(request.read_bytes() + b"\n")
            other = self.temp / f"{name}-LF.lean"
            self.invoke(code, moved, "--write", other)
            for x, y in ((moved, proof), (request, other)):
                self.invoke(2, x, "--verify", y, diagnostic="certificate mismatch")
            self.assertNotEqual(new.read_bytes(), other.read_bytes())
        for a, b in permutations(CASES, 2):
            self.invoke(2, FIX / f"{a}.json", "--verify", FIX / f"{b}.lean",
                        diagnostic="certificate mismatch")

    def test_never_compile_supplied_source_or_overwrite(self):
        request, candidate = FIX / "wrapped.json", self.temp / "untrusted.lean"
        raw = (FIX / "wrapped.lean").read_bytes()
        marker = self.temp / "executed"
        for bad in [raw + f'\n#eval IO.FS.writeFile "{marker}" "ran"\n'.encode(), raw[:-1],
                    raw.replace(b"theorem result", b"theorem changed")]:
            candidate.write_bytes(bad)
            self.invoke(2, request, "--verify", candidate, diagnostic="certificate mismatch")
            self.assertFalse(marker.exists())
            self.assertEqual(candidate.read_bytes(), bad)
        self.invoke(2, request, "--write", candidate)
        self.assertEqual(candidate.read_bytes(), bad)

    def test_malformed(self):
        path = self.temp / "bad.json"
        obj = data()
        for raw in (b"{", b"\xff", b" " * (128 * 1024 + 1), b"null",
                    b'{"starts": [0,0,0,0], ' + encoded(obj)[1:]):
            path.write_bytes(raw)
            self.invoke(2, path)
        for edit in [
            {"starts": [True, 0, 0, 0]}, {"starts": [0, 1.0, 0, 0]},
            {"starts": [0, 2**31, 0, 0]}, {"starts": [-5, 7, 1, -1]},
            {"intervals": [[0, -1]] * 4}, {"intervals": [0, 1]},
            {"patch": [[1], [1, 2]]}, {"patch": []}, {"patch": [[1]] * 5},
            {"original": [[0] * 65]}, {"original": [[]]}, {"source": {}},
            {"target": data("saturated")["target"]}, {"backend": "gpu"},
            {"jax": "unverified"}, {"wrap": [True] * 4},
        ]:
            with self.assertRaises(ValueError, msg=str(edit.keys())):
                parse(encoded(obj | edit))
        for side, fragment in product(("source", "target"), ("dynamic_slice", "compare  LT", "result[0]")):
            obj = data()
            obj[side]["stablehlo"] = obj[side]["stablehlo"].replace(fragment, "forged", 1)
            with self.assertRaisesRegex(ValueError, "StableHLO"):
                parse(encoded(obj))

    def test_every_observation_checked(self):
        # Change one cell at each of the eight ports, including the reference address trace.
        blocks = ["import StableHLO.Window"]
        for i, (side, run, port) in enumerate(product(("source", "target"), ("words", "probe"),
                                                      ("cache", "view"))):
            obj = data()
            obj[side][run][port][0][0] += 1
            report, proof = certificate(encoded(obj))
            self.assertEqual(report["error"], "observation_mismatch")
            self.assertEqual((report["detail"]["side"], report["detail"]["run"],
                              report["detail"]["port"]), (side, run, port))
            blocks.extend([f"namespace Edit{i}", proof.decode().split("\n", 1)[1], f"end Edit{i}"])
        replay("\n".join(blocks).encode())

    def test_outside_the_measured_call(self):
        obj = data()
        obj["target"]["stablehlo"] = template((4, 5), (3, 3), (3, 2), (True, True, False, True))
        report, bad = certificate(encoded(obj))
        self.assertFalse(report["accepted"])
        self.assertEqual(report["word_mismatches"], 0)
        self.assertEqual(report["origin_mismatches"], 0)
        self.assertEqual(report["detail"]["starts"], [-1, 7, -1, -1])
        self.assertEqual(report["detail"]["port"], "view")
        replay(bad)
        obj["intervals"][2] = [0, 4]
        report, good = certificate(encoded(obj))
        self.assertTrue(report["accepted"])
        replay(good)

    def test_limit_and_signed_extrema(self):
        for shape in ((1, 64), (64, 1), (8, 8)):
            obj = data()
            rows, cols = shape
            obj["original"] = [[-1] * cols] * rows
            obj["patch"] = [[2**31 - 1] * cols] * rows
            obj["starts"] = [-(2**31), 2**31 - 1] * 2
            obj["intervals"] = [[-(2**31), 2**31 - 1]] * 4
            ids = [[64 + r * cols + c for c in range(cols)] for r in range(rows)]
            for side, mask in (("source", None), ("target", (False,) * 4)):
                obj[side] = dict(stablehlo=template(shape, shape, shape, mask),
                                 words=dict(cache=obj["patch"], view=obj["patch"]),
                                 probe=dict(cache=ids, view=ids))
            report, proof = certificate(encoded(obj))
            self.assertTrue(report["accepted"])
            self.assertEqual(report["start_tuples"], 2**128)
            replay(proof)


if __name__ == "__main__":
    unittest.main()
