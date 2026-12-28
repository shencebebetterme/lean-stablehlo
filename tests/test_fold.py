"""Exercise MLIR mutation, the proof gate and rejection of a typed counterexample."""

import json
from pathlib import Path
import subprocess
import sys
import unittest

from jax import lax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import check_mlir
import export_examples
import fold_transpose
from replay_qkt import interpret


def script(name, *flags):
    return subprocess.run(
        [sys.executable, ROOT / "tools/fold_transpose.py", *flags, ROOT / f"examples/mlir/{name}.mlir"],
        text=True, capture_output=True, timeout=90,
    )


class Fold(unittest.TestCase):
    def test_fold_rhs_and_replay(self):
        original = (ROOT / "examples/mlir/qkt_before.mlir").read_text()
        expected = (ROOT / "examples/mlir/qkt_after.mlir").read_text()
        run = script("qkt_before")
        self.assertEqual(run.returncode, 0, run)
        self.assertTrue(json.loads(run.stderr)["kernel_replay"])
        self.assertEqual(check_mlir.extract(run.stdout), check_mlir.extract(expected))
        self.assertEqual((ROOT / "examples/mlir/qkt_before.mlir").read_text(), original)

    def test_fold_lhs_and_batch_axes(self):
        def model(x, y):
            return lax.dot_general(lax.transpose(x, (1, 2, 0)), y, (((1,), (2,)), ((2,), (0,))))

        x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        y = np.arange(40, dtype=np.float32).reshape(2, 5, 4)
        before = export_examples.lower_dot(model, x.shape, y.shape)
        code, report, after, proof = fold_transpose.checked_candidate(before, "lhs", 0)
        self.assertEqual(code, 0, report)
        self.assertIn("rewrite.SameInputs", proof)
        self.assertTrue(report["kernel_replay"])
        self.assertEqual(check_mlir.extract(after).plan["lhs"], {
            "ops": [], "batching_dimensions": [0], "contracting_dimensions": [2],
        })
        np.testing.assert_array_equal(interpret(before, x, y), interpret(after, x, y))

    def test_refuse_free_axis_swap(self):
        before = (ROOT / "examples/mlir/swap_free_axes.mlir").read_text()
        # The raw candidate is well typed. Its function type omits the
        # order in which equal-sized free dimensions are read.
        candidate = fold_transpose.propose(before, "rhs")
        self.assertEqual(check_mlir.extract(before).plan["shape"],
                         check_mlir.extract(candidate).plan["shape"])
        run = script("swap_free_axes")
        self.assertEqual(run.returncode, 1, run)
        self.assertEqual(run.stdout, "")
        report = json.loads(run.stderr)
        self.assertEqual(report["status"], "operand_mismatch")
        self.assertEqual(report["witness"]["side"], "rhs")
        x = np.arange(12, dtype=np.float32).reshape(4, 3)
        y = np.arange(12, dtype=np.float32).reshape(2, 2, 3)
        self.assertFalse(np.array_equal(interpret(before, x, y), interpret(candidate, x, y)))

    def test_no_output_on_unknown(self):
        def model(x, y):
            return export_examples.swap_free_axes(x, lax.reshape(y, (2, 2, 3)))

        original = export_examples.lower_dot(model, (4, 3), (4, 3))
        code, report, after, proof = fold_transpose.checked_candidate(original, "rhs", 0)
        self.assertEqual(code, 3, report)
        self.assertEqual(report["status"], "unknown")
        self.assertIsNone(after)
        self.assertIsNone(proof)
        self.assertEqual(fold_transpose.checked_candidate(original, "rhs", 12)[0], 1)

    def test_do_not_fold_no_transpose(self):
        with self.assertRaisesRegex(ValueError, "does not end in transpose"):
            fold_transpose.propose((ROOT / "examples/mlir/qkt_after.mlir").read_text(), "rhs")


if __name__ == "__main__":
    unittest.main()
