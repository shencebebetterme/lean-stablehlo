"""GQA rewrites, live-prefix preconditions and the weaker dot contract."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from check_mlir import ir, make_ir_context
import fold_gqa
import gqa_mlir
from replay_gqa import cache_mlir, product_mlir
from replay_qkv import CPU, compare, interpret


def example(name):
    return ROOT / "examples/gqa" / f"{name}.mlir"


def cli(name, *args):
    return subprocess.run([sys.executable, ROOT / "tools/fold_gqa.py", example(name), *map(str, args)],
                          text=True, capture_output=True, timeout=150)


def verified(text):
    with make_ir_context():
        if not ir.Module.parse(text).operation.verify():
            raise AssertionError("control should pass MLIR verification")
    return text


class GQA(unittest.TestCase):
    def test_release(self):
        run = cli("cache_original", "--cursor", 63)
        self.assertEqual(run.returncode, 3, run)
        self.assertFalse(run.stdout)
        run = cli("cache_original", "--allow-live-prefix", "--cursor", 63)
        self.assertEqual(run.returncode, 0, run)
        self.assertEqual(json.loads(run.stderr)["status"], "live_prefix")
        self.assertEqual(run.stdout, example("cache_incremental").read_text())
        for cursor in (-1, 64, 2**31):
            run = cli("cache_original", "--cursor", cursor)
            self.assertEqual(run.returncode, 2, run)
            self.assertIn("clamped", run.stderr)
            self.assertFalse(run.stdout)
        run = cli("product_original")
        self.assertEqual(run.returncode, 3, run)
        self.assertEqual(json.loads(run.stderr)["theorem"], "SameInputs")
        self.assertFalse(run.stdout)
        run = cli("product_original", "--allow-same-inputs")
        self.assertEqual(run.returncode, 0, run)
        self.assertEqual(run.stdout, example("product_grouped").read_text())

    def test_certificate_and_witness(self):
        for kind in ("cache", "product"):
            args = [kind + "_original", "--candidate", example(kind + "_tiled"), "--allow-same-inputs"]
            run = cli(*args)
            self.assertEqual(run.returncode, 1, run)
            self.assertEqual(json.loads(run.stderr)["witness"]["query_head"], 1)
            self.assertFalse(run.stdout)
            run = cli(*args, "--emit-lean")
            self.assertEqual(run.returncode, 1, run)
            self.assertIn("theorem rejected", run.stdout)
            self.assertEqual(run.stdout, example(kind + "_tiled").with_suffix(".lean").read_text())

    def test_independent_jax_and_degenerate_routes(self):
        for builder, plan in ((cache_mlir, "incremental"), (product_mlir, "grouped")):
            for h, g, name in ((2, 3, plan), (1, 3, "tiled"), (2, 1, "tiled")):
                dims = (2, h, g, 6, 3, 2)
                source, target = builder(*dims), builder(*dims, name)
                code, report, output, _ = fold_gqa.checked_candidate(
                    source, target, allow_live_prefix=True, allow_same_inputs=True)
                self.assertEqual(code, 0, report)
                self.assertEqual(output, target)

    def test_nonuniform_products(self):
        # QK^T and PV have unequal free and contracting dimensions. Small
        # integers are exact in f32 for every possible reduction tree.
        rng = np.random.default_rng(22)
        for depth, columns in ((8, 11), (11, 8)):
            source = product_mlir(2, 2, 3, 4, depth, columns)
            _, _, target, _ = fold_gqa.checked_candidate(source, allow_same_inputs=True)
            args = [rng.integers(-8, 9, shape).astype(np.float32)
                    for shape in ((2, 6, 4, depth), (2, 2, depth, columns))]
            expected = args[0] @ np.repeat(args[1], 3, axis=1)
            for text in (source, target):
                compare(CPU(text)(*args), (expected,))
                compare(interpret(text, *args), (expected,))

    def test_two_invalid_states(self):
        source = cache_mlir(1, 2, 3, 4, 1, 2)
        code, _, target, _ = fold_gqa.checked_candidate(source, cursor=2, allow_live_prefix=True)
        self.assertEqual(code, 0)
        raw = np.ones((1, 2, 4, 1), np.float32)
        fresh = np.full((1, 2, 2, 1), 2, np.float32)
        # A hypothetical unchecked overflow silently overwrites a live slot.
        args = (raw, np.repeat(raw, 3, 1), fresh, np.array(3, np.int32))
        for text in (source, target):
            outputs = CPU(text)(*args)
            compare(interpret(text, *args), outputs)
            self.assertEqual(outputs[0][0, 0, :, 0].tolist(), [1, 1, 2, 2])
        with self.assertRaisesRegex(ValueError, "clamped"):
            fold_gqa.checked_candidate(source, cursor=3)
        # Even a valid cursor alone cannot establish the prefix invariant.
        args = (raw, np.zeros((1, 6, 4, 1), np.float32), fresh, np.array(2, np.int32))
        self.assertEqual(CPU(source)(*args)[1][0, 0, 0, 0], 1)
        self.assertEqual(CPU(target)(*args)[1][0, 0, 0, 0], 0)

    def test_cache_mutations(self):
        source = example("cache_original").read_text()
        target = example("cache_incremental").read_text()
        for text in (source.replace("dense<0>", "dense<1>", 1),
                     source.replace("%c_0, %arg3", "%arg3, %c_0"),
                     source.replace("%arg0, %arg2, %c", "%arg0, %arg2, %arg3"),
                     source.replace("broadcast_in_dim %0", "broadcast_in_dim %arg0"),
                     source.replace("return %0, %2", "return %arg0, %2"),
                     source.replace("mhlo.num_replicas = 1", "mhlo.num_replicas = 2"),
                     source.replace("xf32>", "xf64>"),
                     source.replace("tensor<i32>", "tensor<i64>")):
            self.assertNotEqual(text, source)
            with self.assertRaises(ValueError):
                gqa_mlir.extract(verified(text))
        for text in (target.replace("return %0, %3", "return %0, %arg1"),
                     target.replace("result[0]", "altered"),
                     target.replace("%arg1, %2, %c, %c_0, %arg3", "%arg1, %2, %c, %c_0, %c"),
                     target.replace("dims = [0, 1, 3, 4]", "dims = [0, 1, 3, 4] {test.x = 1 : i32}")):
            self.assertNotEqual(text, target)
            with self.assertRaises(ValueError):
                fold_gqa.checked_candidate(source, verified(text))

    def test_dot_mutations(self):
        source = example("product_original").read_text()
        target = example("product_grouped").read_text()
        for variant in (source, target):
            for text in (variant.replace("DEFAULT, DEFAULT", "HIGH, HIGH"),
                         variant.replace("DEFAULT, DEFAULT", "DEFAULT"),
                         variant.replace(", precision = [DEFAULT, DEFAULT]", ""),
                         variant.replace("[0, 1] x [0, 1]", "[1, 0] x [1, 0]")
                         .replace("1x14x1x27x", "14x1x1x27x").replace("1x2x7x1x27x", "2x1x7x1x27x"),
                         variant.replace("xf32>", "xf64>")):
                self.assertNotEqual(text, variant)
                with self.assertRaises(ValueError):
                    gqa_mlir.extract(verified(text), gqa_mlir.extract(source)[0] if variant == target else None)
        with self.assertRaisesRegex(ValueError, "cursor"):
            fold_gqa.checked_candidate(source, target, cursor=0)

    def test_reparse_and_fail_closed(self):
        original = example("cache_original")
        with patch.object(fold_gqa, "propose", return_value=example("cache_tiled").read_text()):
            code, _, output, _ = fold_gqa.checked_candidate(original.read_text())
            self.assertEqual(code, 1)
            self.assertIsNone(output)
        stdout, stderr = StringIO(), StringIO()
        with patch.object(fold_gqa, "replay", side_effect=ValueError("kernel failed")), \
                patch.object(sys, "argv", ["cmd", str(original), "--emit-lean"]), \
                redirect_stdout(stdout), redirect_stderr(stderr):
            self.assertEqual(fold_gqa.main(), 2)
        self.assertFalse(stdout.getvalue())
        self.assertEqual(json.loads(stderr.getvalue())["status"], "invalid")


if __name__ == "__main__":
    unittest.main()
