"""Offline profile CLI, certificate and mutation tests."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "examples/profile"


class Profiles(unittest.TestCase):
    def invoke(self, code, *args, diagnostic=None):
        proc = subprocess.run([sys.executable, "tools/check_profile.py", *args],
                              cwd=ROOT, text=True, capture_output=True)
        self.assertEqual(proc.returncode, code, proc.stderr)
        if code == 2:
            self.assertEqual(proc.stdout, "")
            self.assertTrue(proc.stderr)
        else:
            self.assertEqual(proc.stderr, "")
        if diagnostic:
            self.assertIn(diagnostic, proc.stderr)
        return proc.stdout

    def test_certificates(self):
        for name, code in (("aligned", 0), ("dense", 1)):
            cert = self.invoke(code, "--emit-lean", FIX / f"{name}.json")
            proof, request = FIX / f"{name}.lean", FIX / f"{name}.json"
            self.assertEqual(cert.encode(), proof.read_bytes())
            report = json.loads(self.invoke(code, "--verify-lean", proof, request))
            self.assertTrue(report["certificate_verified"])
            self.assertFalse(report["mlir_checked"])
            self.assertIsNone(report["mlir_sha256"])
            self.assertEqual(report["request_sha256"], sha256(request.read_bytes()).hexdigest())
        rejected = json.loads(self.invoke(1, FIX / "dense.json"))
        self.assertEqual(rejected["witness"], [1, 9])

    def test_exact_binding_and_untrusted_proof(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "request.json"
            cert = Path(tmp) / "proof.lean"
            marker = Path(tmp) / "should-never-exist"
            request, proof = FIX / "aligned.json", FIX / "aligned.lean"
            path.write_bytes(request.read_bytes() + b"\n")
            self.invoke(2, "--verify-lean", proof, path, diagnostic="certificate mismatch")
            for stale in (FIX / "dense.lean", FIX / "aligned-mlir.lean"):
                self.invoke(2, "--verify-lean", stale, request, diagnostic="certificate mismatch")
            for suffix in (b"\n", f'#eval IO.FS.writeFile "{marker}" "ran"\n'.encode()):
                cert.write_bytes(proof.read_bytes() + suffix)
                self.invoke(2, "--verify-lean", cert, request, diagnostic="certificate mismatch")
                self.assertFalse(marker.exists())
            # Even an unchanged raw hash cannot authenticate a different theorem.
            cert.write_bytes(proof.read_bytes().replace(b"theorem reads", b"theorem ignored"))
            self.invoke(2, "--verify-lean", cert, request, diagnostic="certificate mismatch")
            self.invoke(2, "--emit-lean", "--verify-lean", proof, request)

    def test_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "request.json"
            for field, key, value, reason in [
                ("batch", "steps", 3, "batch_range"), ("width", "steps", 4, "block_range"),
                ("target", "block", 3, "reshape"), ("target", "bias", 2, "broadcast"),
                ("target", "rows", 3, "slice"), ("target", "rows", 1, "layout_changed"),
            ]:
                data = json.loads((FIX / "aligned.json").read_text())
                data[field][key] = value
                path.write_text(json.dumps(data))
                self.assertEqual(json.loads(self.invoke(1, path))["reason"], reason)
            for bad in (True, 0, -1, 2**31, "1"):
                data["width"]["step"] = bad
                path.write_text(json.dumps(data))
                self.assertEqual(self.invoke(2, "--emit-lean", path), "")
            original = (FIX / "aligned.json").read_text()
            path.write_text(original.replace('"step": 1', '"step": 1, "step": 1', 1))
            self.invoke(2, path, diagnostic="duplicate JSON field")
            path.write_text(original.replace('"steps": 2', '"steps": 2147483647', 1))
            self.invoke(2, path, diagnostic="i32 endpoint")

    def test_singleton_and_large_grid(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "request.json"
            data = json.loads((FIX / "aligned.json").read_text())
            data["width"].update(step=3, steps=0)
            path.write_text(json.dumps(data))
            self.invoke(0, path)
            data["source"].update(max_batch=10**9, max_blocks=10**8)
            data["batch"]["steps"] = 10**9 - 1
            data["width"].update(step=4, steps=10**8 - 2)
            path.write_text(json.dumps(data))
            self.assertEqual(json.loads(self.invoke(0, path))["shapes"], 99999999000000000)


if __name__ == "__main__":
    unittest.main()
