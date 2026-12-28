"""Exercise the QKV gate against independently lowered and mutated StableHLO."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from check_mlir import ir, make_ir_context
import fuse_qkv
import qkv_mlir
from replay_qkv import CPU, affine_qkv, compare, interpret, lower, project, standalone


def example(name):
    return ROOT / f"examples/mlir/qkv_{name}.mlir"


def cli(*args):
    return subprocess.run([sys.executable, ROOT / "tools/fuse_qkv.py", example("original"), *args],
                          capture_output=True, text=True, timeout=150)


def verified(text):
    with make_ir_context():
        if not ir.Module.parse(text).operation.verify():
            raise AssertionError("negative control must pass ordinary MLIR verification")
    return text


class FuseQKV(unittest.TestCase):
    def test_release_and_counterexample(self):
        run = cli()
        self.assertEqual(run.returncode, 0, run)
        self.assertEqual(run.stdout, example("fused").read_text())
        self.assertEqual(json.loads(run.stderr)["theorem"], "CorrectAffine")
        run = cli("--candidate", example("swapped"))
        self.assertEqual(run.returncode, 1, run)
        self.assertFalse(run.stdout)
        self.assertEqual(json.loads(run.stderr)["starts"], [384, 0, 768])
        run = cli("--candidate", example("swapped"), "--emit-lean")
        self.assertEqual(run.returncode, 1, run)
        self.assertIn("checked : rewrite.Different .query", run.stdout)
        self.assertIn("rejected : ¬rewrite.Correct", run.stdout)

    def test_independent_jax_gqa(self):
        def qkv(x, q, k, v):
            packed = project(x, jnp.concatenate([q, k, v]))
            return packed[..., :8], packed[..., 8:10], packed[..., 10:]

        rng = np.random.default_rng(19)
        args = [rng.integers(-128, 128, shape, np.int8)
                for shape in ((2, 1, 3, 7), (8, 7), (2, 7), (2, 7))]
        src = standalone((2, 1, 3), 7, (8, 2, 2))
        candidate = lower(jax.jit(qkv), *args)
        code, report, approved, _ = fuse_qkv.checked_candidate(src, candidate)
        self.assertEqual(code, 0)
        self.assertEqual(report["starts"], (0, 8, 10))
        self.assertEqual(candidate, approved)
        expected = [(args[0].astype(np.int64) @ w.T).astype(np.int32) for w in args[1:]]
        for text in (src, approved):
            compare(CPU(text)(*args), expected)
            compare(interpret(text, *args), expected)

    def test_overlap_witness_for_every_port(self):
        widths = (8, 2, 2)
        before = standalone((), 7, widths)
        target = fuse_qkv.propose(before)
        edits = (("[0:8]", "[1:9]"), ("[8:10]", "[7:9]"), ("[10:12]", "[9:11]"))
        for slot, (correct, shifted) in enumerate(edits):
            wrong = verified(target.replace(correct, shifted))
            code, report, output, proof = fuse_qkv.checked_candidate(before, wrong)
            witness = report["witness"]
            self.assertEqual(code, 1)
            self.assertIsNone(output)
            self.assertEqual(witness["output_index"], [0])
            self.assertEqual(witness["port"], qkv_mlir.PORTS[slot])
            self.assertIn(f"Different .{witness['port']}", proof)
            x = np.zeros(7, np.int8)
            weights = [np.zeros((n, 7), np.int8) for n in widths]
            x[tuple(witness["activation_one"])] = 1
            weights[slot][tuple(witness["weight_one"])] = 1
            for text, expected in ((before, 1), (wrong, 0)):
                actual = interpret(text, x, *weights)
                compare(CPU(text)(x, *weights), actual)
                self.assertEqual(actual[slot][0], expected)

    def test_static_bounds_and_types(self):
        src = standalone((2,), 4, (4, 4, 4))
        for text in (standalone((0,), 4), standalone((2,), 0), standalone((1,), 131072),
                     standalone((2,), 4, (4, 4, 0)), src.replace("xi8>", "xui8>"),
                     src.replace("xi32>", "xi8>"), src.replace("x [1]", "x [0]"),
                     src.replace("DEFAULT, DEFAULT", "HIGH, HIGH"),
                     src.replace("DEFAULT, DEFAULT", "DEFAULT"),
                     src.replace(", precision = [DEFAULT, DEFAULT]", ""),
                     src.replace("return %0, %1, %2", "return %1, %0, %2"),
                     src.replace("dot_general %arg0, %arg2", "dot_general %arg0, %arg1"),
                     src.replace("mhlo.num_replicas = 1", "mhlo.num_replicas = 2")):
            with self.subTest(text=text):
                self.assertNotEqual(src, text)
                with self.assertRaises(ValueError):
                    qkv_mlir.source(verified(text), "main")

    def test_reject_noncanonical_target(self):
        before = example("original").read_text()
        target = example("fused").read_text()
        for text in (target.replace("%arg1, %arg2, %arg3", "%arg2, %arg1, %arg3"),
                     target.replace("DEFAULT, DEFAULT", "HIGHEST, HIGHEST"),
                     target.replace("0:384]", "0:768:2]"),
                     target.replace("return %2, %3, %4", "return %2, %2, %4"),
                     target.replace("result[1]", "changed"),
                     target.replace("dim = 0 :", "dim = 0 {test.unknown = true} :")):
            with self.subTest(text=text):
                self.assertNotEqual(text, target)
                with self.assertRaises(ValueError):
                    fuse_qkv.checked_candidate(before, verified(text))

    def test_reparse_final_strings_and_fail_closed_on_replay(self):
        before = example("original").read_text()
        with patch.object(fuse_qkv, "propose", return_value=example("swapped").read_text()):
            code, report, output, _ = fuse_qkv.checked_candidate(before)
            self.assertEqual(code, 1)
            self.assertEqual(report["witness"]["port"], "query")
            self.assertIsNone(output)
        for args in ([], ["--emit-lean"]):
            stdout, stderr = StringIO(), StringIO()
            with patch.object(fuse_qkv, "replay", side_effect=ValueError("kernel failed")), \
                    patch.object(sys, "argv", ["cmd", str(example("original")), *args]), \
                    redirect_stdout(stdout), redirect_stderr(stderr):
                self.assertEqual(fuse_qkv.main(), 2)
            self.assertFalse(stdout.getvalue())
            self.assertEqual(json.loads(stderr.getvalue())["status"], "invalid")

    def test_private_context_unchanged(self):
        u = np.ones((2, 4), np.uint8)
        w = np.ones((3, 4), np.int8)
        src = lower(jax.jit(affine_qkv), u, np.array(117, np.uint8), w, w, w)
        fused = fuse_qkv.propose(src, "qkv")
        for modified in (fused.replace("stablehlo.add %", "stablehlo.subtract %", 1),
                         fused.replace("dense<128>", "dense<127>", 1)):
            self.assertNotEqual(fused, modified)
            with self.assertRaisesRegex(ValueError, "context"):
                fuse_qkv.checked_candidate(src, verified(modified), "qkv")
        with self.assertRaises(ValueError):
            fuse_qkv.checked_candidate(src)


if __name__ == "__main__":
    unittest.main()
