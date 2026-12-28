"""Integration tests for the compiled checker. Python standard library only."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / ".lake/build/bin/shlo-check"


def invoke(data, *args):
    return subprocess.run(
        [CHECKER, *args, "-"], cwd=ROOT, capture_output=True, text=True,
        input=data if isinstance(data, str) else json.dumps(data), timeout=15,
    )


def fixture(name):
    return json.loads((ROOT / f"examples/{name}.json").read_text())


def chain(shape, before, after):
    return {"input": shape, "before": before, "after": after}


def reshape(*dims):
    return {"op": "reshape", "shape": list(dims)}


def transpose(dims, perm):
    return {"op": "transpose", "shape": dims, "permutation": perm}


def broadcast(dims, axes):
    return {"op": "broadcast_in_dim", "shape": dims, "broadcast_dimensions": axes}


class Checker(unittest.TestCase):
    def run_checker(self, data, code=0, limit=None):
        args = ["--limit", str(limit)] if limit is not None else []
        run = invoke(data, *args)
        self.assertEqual(run.returncode, code, run)
        report = json.loads(run.stdout)
        dot = isinstance(data, dict) and data.get("kind") == "dot_general"
        decisive = ["same_inputs", "operand_mismatch"] if dot else ["equivalent", "different"]
        self.assertEqual(report["status"], (decisive + ["invalid", "unknown"])[code])
        return report

    def test_attention_no_scan(self):
        report = self.run_checker(fixture("attention"), limit=0)
        self.assertEqual(report["output_elements"], 2**31)
        self.assertEqual(report["method"], "normalize")
        self.assertEqual((report["before_steps"], report["normalized_before_steps"]), (2, 1))

    def test_cycle_witness(self):
        result = self.run_checker(fixture("cycle"), 1, limit=0)
        self.assertEqual(result["method"], "axes")
        self.assertEqual(result["witness"], {
            "output": {"index": [0, 1, 0], "offset": 2},
            "before_input": {"index": [1, 0, 0], "offset": 4},
            "after_input": {"index": [0, 1, 0], "offset": 2},
        })

    def test_inverse_nonuniform_shape(self):
        program = chain([2, 3, 4], [
            transpose([3, 4, 2], [1, 2, 0]),
            transpose([2, 3, 4], [2, 0, 1]),
        ], [])
        self.assertEqual(self.run_checker(program, limit=0)["normalized_before_steps"], 0)

    def test_reshape_chain(self):
        self.run_checker(chain([2, 3, 4], [reshape(24), reshape(4, 6)], [reshape(4, 6)]), limit=0)

    def test_scalar_empty_and_zero_axes(self):
        self.run_checker(chain([], [transpose([], [])], []), limit=0)
        self.run_checker(chain([], [broadcast([0, 7], [])], [broadcast([0, 7], [])]))
        self.run_checker(chain([0, 3], [reshape(2, 0, 3)], [reshape(0, 1), reshape(2, 0, 3)]))
        result = self.run_checker(chain([0, 2, 2], [transpose([0, 2, 2], [0, 2, 1])], []), limit=0)
        self.assertEqual(result["method"], "axes")
        self.assertEqual(result["output_elements"], 0)

    def test_unsorted_broadcast_and_singletons(self):
        self.run_checker(chain([1, 3], [broadcast([2, 3, 2], [2, 1])],
                               [broadcast([2, 3, 2], [0, 1])]), limit=0)

    def test_mixed_scan_bounds(self):
        req = fixture("mixed")
        self.assertEqual(self.run_checker(req, 3, limit=5)["positions_checked"], 5)
        self.assertEqual(self.run_checker(req, limit=6)["method"], "scan")
        req = chain([2, 3], [transpose([3, 2], [1, 0]), reshape(6)], [reshape(6)])
        self.run_checker(req, 3, limit=1)
        found = self.run_checker(req, 1, limit=2)
        self.assertEqual(found["witness"]["output"]["offset"], 1)
        self.assertEqual(found["witness"]["before_input"]["offset"], 3)

    def test_reject_invalid(self):
        cases = [
            ("{", None),
            ({"before": [], "after": []}, "missing"),
            (chain([2], [], []) | {"future": 1}, "unexpected"),
            (chain([-1], [], []), "nonnegative"),
            (chain([2**63], [], []), "64 bits"),
            (chain([1.5], [], []), "nonnegative"),
            (chain(["2"], [], []), "nonnegative"),
            (chain([2], [{"op": "negate", "shape": [2]}], []), "unsupported"),
            (chain([2], [reshape(2) | {"dims": []}], []), "unexpected"),
            (chain([2], [reshape(3)], []), "element count"),
            (chain([2], [reshape(1, 2)], []), "output shapes"),
            (chain([2, 2], [transpose([2, 2], [1, 1])], []), "exactly once"),
            (chain([2, 2], [transpose([2, 2], [0, 2])], []), "outside"),
            (chain([2, 2], [transpose([2, 2], [0])], []), "entries"),
            (chain([2, 2], [transpose([4], [0])], []), "ranks"),
            (chain([2, 3], [transpose([2, 3], [1, 0])], []), "shape"),
            (chain([2, 2], [broadcast([2, 2], [0, 0])], []), "unique"),
            (chain([2], [broadcast([3, 4], [1])], []), "incompatible"),
            (chain([2], [broadcast([3, 4], [2])], []), "outside"),
        ]
        for req, word in cases:
            with self.subTest(req=req):
                error = self.run_checker(req, 2)["error"]
                if word:
                    self.assertIn(word, error)

    def test_dot_symbolic_positive(self):
        report = self.run_checker(fixture("qkt"), limit=0)
        self.assertEqual(report["ordered_pairs"], 2**34)
        self.assertEqual(report["output_shape"], [2, 16, 2048, 4096])
        self.assertEqual(report["contracting_shape"], [64])

    def test_dot_symbolic_negative(self):
        report = self.run_checker(fixture("qkt-wrong"), code=1, limit=0)
        self.assertEqual(report["witness"], {
            "side": "rhs", "canonical": [0, 0, 1, 0],
            "before_input": [0, 0, 1, 0], "after_input": [0, 0, 0, 1],
        })

    def test_dot_empty_and_outer_products(self):
        def dot(a, b, shape, dims):
            feed = {"ops": [], "batching_dimensions": [], "contracting_dimensions": dims}
            op = {"lhs": feed, "rhs": feed, "shape": shape}
            return {"kind": "dot_general", "lhs_input": a, "rhs_input": b, "before": op, "after": op}
        for req, pairs in [
            (dot([0], [0], [], [0]), 0), (dot([7], [5], [7, 5], []), 35),
            (dot([], [], [], []), 1), (dot([0, 2], [4, 2], [0, 4], [1]), 0),
        ]:
            with self.subTest(req=req):
                self.assertEqual(self.run_checker(req, limit=0)["ordered_pairs"], pairs)

    def test_dot_reject_invalid_dimensions(self):
        for field, value, msg in [
            ("contracting_dimensions", [1], "transpose requires equal"),
            ("batching_dimensions", [0, 1, 1], "transpose requires equal"),
            ("batching_dimensions", [1, 0], "batching dimensions"),
            ("contracting_dimensions", [2], "contracting dimensions"),
            ("contracting_dimensions", [9], "outside rank"),
        ]:
            req = fixture("qkt")
            req["after"]["rhs"][field] = value
            with self.subTest(field=field, value=value):
                self.assertIn(msg, self.run_checker(req, 2)["error"])
        req = fixture("qkt")
        req["after"]["shape"] = [2, 16, 4096, 2048]
        self.assertIn("dot output", self.run_checker(req, 2)["error"])

    def test_replay_certificates(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "Proof.lean"
            for name, code in [("attention", 0), ("cycle", 1), ("mixed", 0),
                               ("qkt", 0), ("qkt-wrong", 1)]:
                with self.subTest(name=name):
                    result = invoke(fixture(name), "--emit-lean")
                    self.assertEqual(result.returncode, code, result)
                    self.assertIn("by decide +kernel", result.stdout)
                    source.write_text(result.stdout)
                    check = subprocess.run(
                        ["lake", "env", "lean", "-DwarningAsError=true", source],
                        cwd=ROOT, text=True, capture_output=True, timeout=60,
                    )
                    self.assertEqual(check.returncode, 0, check)
                    self.assertIn("'checked' depends on axioms", check.stdout)
                    self.assertNotIn("sorryAx", check.stdout)


if __name__ == "__main__":
    unittest.main()
