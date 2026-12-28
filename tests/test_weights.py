"""Small, offline checks for real BF16 lowering, activation bytes and sparse deployment edits."""

from pathlib import Path
import sys
import tempfile
import unittest

import ml_dtypes
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from qwen_activation import compile_activation
from qwen_deploy import updated
from qwen_weights import execute, expected
from reciprocal_proof import activation_proof, value


class Weights(unittest.TestCase):
    def test_compiled_bf16(self):
        words = np.array([[[0xbe1c, 0x3e1c, 0x3e9c], [0, 0xbe9c, 0x3e9c]]], np.uint16).view(ml_dtypes.bfloat16)
        peak = np.array([value(0x3e9c0000)])
        scale = np.array([value(0x3b1d3a75)])
        gold = expected(words[0], scale[0], peak[0])
        self.assertEqual(int(gold["direct"][0, 0]), -64)
        self.assertEqual(int(gold["reciprocal32"][0, 0]), -63)
        with tempfile.TemporaryDirectory() as tmp:
            result = dict(execute(words, scale, peak, "both", Path(tmp), {}, {}))
        for engine in ("xla", "iree"):
            for mode, profile in (("dynamic", "direct"), ("reciprocal", "reciprocal32"), ("ideal", "ideal")):
                np.testing.assert_array_equal(result[engine + "_" + mode][0], gold[profile], strict=True)
        np.testing.assert_array_equal(result["iree_division64_keep_f64"], result["xla_division64"], strict=True)

    def test_activation(self):
        x = np.array([[[value(0x3e1476fc), 0]]], np.float32)
        d = np.array(value(0x3d29ac8e))
        z = np.array(171, np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            compiled, _ = compile_activation(x, d, z, np.array([[[175, 171]]], np.uint8), "both", Path(tmp))
        self.assertEqual(int(compiled["reciprocal32"][2][0, 0, 0]), 174)
        self.assertEqual(activation_proof(x[0, 0, 0], d, z, 175, 174),
                         (ROOT / "examples/reciprocal/Activation.lean").read_text())
        with self.assertRaises(ValueError):
            activation_proof(x[0, 0, 0], d, z, 174, 175)

    def test_ordered_edit(self):
        w = np.array([[7], [5], [3]], np.int8)
        p = np.array([2, 0, 1])
        row = dict(input=0, reordered_input=1, output=0, original=5, alternate=6)
        self.assertEqual(updated(w, p, [row]).tolist(), [[7], [6], [3]])
        for events in ([row, row], [dict(row, input=1)], [dict(row, original=0)],
                       [dict(row, alternate=128)], [dict(row, output=-1)]):
            with self.assertRaises(ValueError):
                updated(w, p, events)
        self.assertEqual(w.tolist(), [[7], [5], [3]])


if __name__ == "__main__":
    unittest.main()
