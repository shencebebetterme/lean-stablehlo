"""Test real convolution layouts, kernel replay and typed counterexamples."""
import itertools
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from jax import lax
from ml_dtypes import bfloat16
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from export_examples import lower_dot
from fold_conv import checked_pair, extract, propose, replay
from replay_conv import ASYMMETRIC, integer_oracle, lower
from replay_mask import execute, run_cpu


def script(*args):
    return subprocess.run([sys.executable, "tools/fold_conv.py", *args], cwd=ROOT,
                          capture_output=True, text=True, timeout=120)


def inverse(p):
    return tuple(p.index(i) for i in range(4))


class Conv(unittest.TestCase):
    def test_checked_output_and_rejection(self):
        before = "examples/mlir/conv_point.mlir"
        cert = script(before, "--emit-lean")
        self.assertEqual(cert.returncode, 0, cert)
        self.assertEqual(json.loads(cert.stderr)["removed_transposes"], 3)
        self.assertIn("theorem checked : rewrite.Preserves 16", cert.stdout)
        self.assertTrue(replay(cert.stdout, "checked"))
        changed = cert.stdout.replace("Preserves 16", "Preserves 15")
        self.assertFalse(replay(changed, "checked"))
        correct = script(before)
        self.assertEqual(correct.returncode, 0, correct)
        self.assertNotIn("stablehlo.transpose", correct.stdout)
        self.assertEqual(extract(correct.stdout).dims, [[0,2,3,1], [2,3,1,0], [0,2,3,1]])
        bad = script(before, "--candidate", "examples/mlir/conv_wrong.mlir")
        self.assertEqual((bad.returncode, bad.stdout), (1, ""), bad)
        self.assertTrue(json.loads(bad.stderr)["same_geometry"])
        unsupported = script("examples/mlir/qkt_before.mlir")
        self.assertEqual((unsupported.returncode, unsupported.stdout), (2, ""), unsupported)

    def test_non_spatial_axes_and_stride(self):
        original = lower(ASYMMETRIC)
        after = propose(original)
        # Both padding choices produce the same shape. Only the low padding
        # moves, so matching by shape and transpose attributes would miss it.
        changed = after.replace("[2, 1]]", "[1, 2]]")
        self.assertEqual(extract(original).signature, extract(changed).signature)
        code, report, ir, proof = checked_pair(original, changed)
        self.assertEqual((code, ir, proof), (1, None, None))
        self.assertFalse(report["same_geometry"])
        x = np.arange(84, dtype=np.float32).reshape(1, 2, 6, 7)
        w = np.ones((3, 2, 3, 2), dtype=np.float32)
        self.assertTrue(np.any(execute(original, x, w) != execute(changed, x, w)))
        with patch("fold_conv.replay", return_value=False):
            with self.assertRaisesRegex(ValueError, "Lean replay failed"):
                checked_pair(original, after)

    def test_profile(self):
        original = lower(ASYMMETRIC)
        self.assertRaisesRegex(ValueError, "no transposes", propose, propose(original))
        for before, after, error in [
            ("[false, false]", "[true, false]", "reversed windows"),
            ("[2, 1]]", "[-1, 4]]", "nonnegative padding"),
            ("precision DEFAULT", "precision HIGH", "DEFAULT"),
            ("batch_group_count", "custom_key = 1 : i64, batch_group_count", "attributes"),
        ]:
            with self.subTest(change=after), self.assertRaisesRegex(ValueError, error):
                extract(original.replace(before, after))
        def grouped(x, w):
            return lax.conv_general_dilated(x, w, (1,1), "VALID", feature_group_count=2)
        with self.assertRaisesRegex(ValueError, "feature_group_count"):
            extract(lower_dot(grouped, (1,4,3,2), (4,2,1,1)))
        def up(x, w):
            return lax.conv_general_dilated(x, w, (1,1), ((0,0),(0,0)), lhs_dilation=(2,1))
        with self.assertRaisesRegex(ValueError, "input dilation"):
            extract(lower_dot(up, (1,1,3,2), (1,1,1,1)))

    def test_every_permutation_on_each_operand_and_result(self):
        # Use 24 triples, covering all permutations in each position.
        # The three permutation lists are deliberately offset from one another.
        perms = list(itertools.permutations(range(4)))
        lhs, rhs, stride, pad, dilate = ASYMMETRIC
        rng = np.random.default_rng(316)
        x, w = (rng.integers(-4, 5, size=d).astype(np.float32) for d in (lhs,rhs))
        expected = integer_oracle(x, w, stride, pad, dilate)
        for i, a in enumerate(perms):
            b, c = perms[(7*i+3)%24], perms[(5*i+5)%24]
            with self.subTest(input=a, kernel=b, output=c):
                def model(x, w):
                    axes = lax.ConvDimensionNumbers(inverse(a), inverse(b), inverse(c))
                    y = lax.conv_general_dilated(lax.transpose(x, a), lax.transpose(w, b),
                                                 stride, pad, rhs_dilation=dilate,
                                                 dimension_numbers=axes)
                    return lax.transpose(y, inverse(c))
                before = lower_dot(model, lhs, rhs)
                code, report, after, _ = checked_pair(before, propose(before))
                self.assertEqual(code, 0, report)
                self.assertEqual(report["ordered_pairs"], 864)
                self.assertEqual(report["canonical_axes"], [[0,2,3,1], [2,3,1,0], [0,2,3,1]])
                # The interpreter in jaxlib 0.8.2 can abort on a noncanonical
                # input axis order. See docs/convolution.md for exact coverage.
                np.testing.assert_array_equal(run_cpu(before, x, w), expected, strict=True)
                np.testing.assert_array_equal(execute(after, x, w), expected, strict=True)

    def test_chains_and_dtypes(self):
        lhs, rhs, stride, pad, dilate = ASYMMETRIC

        def layers(x, w):
            x = lax.transpose(lax.transpose(x, (0,2,1,3)), (0,1,3,2))
            w = lax.transpose(lax.transpose(w, (1,0,2,3)), (2,3,0,1))
            y = lax.conv_general_dilated(x, w, stride, pad, rhs_dilation=dilate,
                                         dimension_numbers=("NHWC", "HWIO", "NHWC"))
            return lax.transpose(lax.transpose(y, (0,1,3,2)), (0,2,1,3))

        rng = np.random.default_rng(196)
        for dtype in (np.float32, np.float16, bfloat16, np.int32):
            with self.subTest(dtype=dtype):
                before = lower_dot(layers, lhs, rhs, dtype)
                code, report, after, _ = checked_pair(before, propose(before))
                self.assertEqual(code, 0, report)
                self.assertEqual(report["removed_transposes"], 6)
                x, w = (rng.integers(-2, 3, size=d).astype(dtype) for d in (lhs, rhs))
                expected = integer_oracle(x, w, stride, pad, dilate).astype(dtype)
                for module in (before, after):
                    np.testing.assert_array_equal(run_cpu(module, x, w), expected, strict=True)

    def test_post_transpose_only(self):
        lhs, rhs, stride, pad, dilate = ASYMMETRIC

        def result_only(x, w):
            y = lax.conv_general_dilated(x, w, stride, pad, rhs_dilation=dilate)
            return lax.transpose(y, (2, 0, 3, 1))

        before = lower_dot(result_only, lhs, rhs)
        code, report, after, _ = checked_pair(before, propose(before))
        self.assertEqual(code, 0, report)
        self.assertEqual(report["removed_transposes"], 1)
        rng = np.random.default_rng(777)
        x, w = (rng.integers(-2, 3, size=d).astype(np.float32) for d in (lhs, rhs))
        expected = integer_oracle(x, w, stride, pad, dilate).transpose(2, 0, 3, 1)
        for module in (before, after):
            np.testing.assert_array_equal(run_cpu(module, x, w), expected, strict=True)


if __name__ == "__main__":
    unittest.main()
