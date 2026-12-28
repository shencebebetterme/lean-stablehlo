"""Test candidate generation, emitted MLIR and the two-stage proof gate."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from itertools import permutations
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from jax import lax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import check_mlir
from differential import module, run_reference
from export_examples import lower, lower_dot
import fuse_broadcast
from replay_mask import execute
from test_cli import broadcast, invoke, reshape, transpose


def source(name):
    return ROOT / f"examples/mlir/{name}.mlir"


def cli(name, *flags):
    return subprocess.run(
        [sys.executable, ROOT / "tools/fuse_broadcast.py", *flags, source(name)],
        capture_output=True, text=True, timeout=150,
    )


class Fuse(unittest.TestCase):
    def test_abstract_mask_output_and_certificate(self):
        original = source("mask_before").read_text()
        run = cli("mask_before")
        self.assertEqual(run.returncode, 0, run)
        report = json.loads(run.stderr)
        self.assertEqual((report["method"], report["output_elements"]), ("normalize", 2**31))
        self.assertEqual((report["before_steps"], report["after_steps"]), (2, 1))
        self.assertTrue(report["kernel_replay"])
        self.assertEqual(check_mlir.extract(run.stdout), check_mlir.extract(source("mask_after").read_text()))
        self.assertIn("@jit_mask_before", run.stdout)
        self.assertIn('jax.result_info = "result"', run.stdout)
        proof = cli("mask_before", "--emit-lean")
        self.assertEqual(proof.returncode, 0, proof)
        self.assertTrue(json.loads(proof.stderr)["kernel_replay"])
        self.assertIn("theorem checked : rewrite.Equivalent :=", proof.stdout)
        self.assertIn(".broadcastInDim [4, 4096, 32, 4096] [1, 3]", proof.stdout)
        self.assertEqual(source("mask_before").read_text(), original)

    def test_shared_keys_precision_and_order(self):
        before = source("shared_key").read_text()
        code, report, after, proof = fuse_broadcast.checked_candidate(before)
        self.assertEqual(code, 0, report)
        self.assertEqual(report["ordered_pairs"], 2**34)
        self.assertEqual(report["status"], "same_inputs")
        self.assertIn("rewrite.SameInputs", proof)
        fn = check_mlir.extract(after)
        self.assertEqual(fn.precision, check_mlir.extract(before).precision)
        self.assertEqual(fn.plan["rhs"]["ops"], [broadcast([2, 16, 64, 4096], [0, 3, 2])])
        with self.assertRaisesRegex(ValueError, "one entry per operand"):
            fuse_broadcast.propose(before.replace("[DEFAULT, DEFAULT]", "[HIGHEST]"))

    def test_interleaved_dot_paths(self):
        def fn(x, y):
            a = lax.broadcast_in_dim(x, (4, 2, 3), (1, 2))
            b = lax.broadcast_in_dim(y, (4, 5, 3), (1, 2))
            c = lax.transpose(a, (1, 0, 2))
            d = lax.transpose(b, (1, 0, 2))
            return lax.dot_general(c, d, (((2,), (2,)), ((1,), (1,))))

        x = np.arange(6, dtype=np.float32).reshape(2, 3)
        y = np.arange(15, dtype=np.float32).reshape(5, 3)
        before = lower_dot(fn, x.shape, y.shape)
        self.assertLess(before.rindex("broadcast_in_dim"), before.index("transpose"))
        code, report, after, _ = fuse_broadcast.checked_candidate(before)
        self.assertEqual(code, 0, report)
        for side in ("lhs", "rhs"):
            ops = check_mlir.extract(after).plan[side]["ops"]
            self.assertEqual([op["broadcast_dimensions"] for op in ops], [[0, 2]])
        expected = np.broadcast_to(x @ y.T, (4, 2, 5))
        for text in (before, after):
            np.testing.assert_array_equal(execute(text, x, y), expected, strict=True)

    def test_two_runs_around_reshape(self):
        def fn(x):
            a = lax.transpose(lax.broadcast_in_dim(x, (4, 2, 3), (1, 2)), (2, 0, 1))
            b = lax.reshape(a, (2, 3, 4))
            c = lax.transpose(b, (1, 2, 0))
            return lax.broadcast_in_dim(c, (5, 3, 4, 2), (1, 2, 3))

        x = np.arange(6, dtype=np.int32).reshape(2, 3)
        before = lower(fn, x.shape, x.dtype)
        code, report, after, _ = fuse_broadcast.checked_candidate(before)
        self.assertEqual(code, 0, report)
        self.assertEqual((report["before_steps"], report["after_steps"]), (5, 3))
        self.assertEqual(check_mlir.extract(after).steps, [
            broadcast([3, 4, 2], [2, 0]), reshape(2, 3, 4), broadcast([5, 3, 4, 2], [3, 1, 2]),
        ])
        np.testing.assert_array_equal(execute(before, x), execute(after, x), strict=True)

    def test_scalar_singleton_and_empty(self):
        for shape, mid, dims, perm, expected in [
            ((), (4, 3), (), (1, 0), []),
            ((1, 4), (2, 3, 4), (0, 2), (2, 0, 1), [1, 0]),
            ((0, 3), (2, 0, 3), (1, 2), (2, 0, 1), [2, 0]),
        ]:
            with self.subTest(shape=shape):
                def fn(x):
                    return lax.transpose(lax.broadcast_in_dim(x, mid, dims), perm)

                x = np.arange(1, int(np.prod(shape)) + 1, dtype=np.int32).reshape(shape)
                before = lower(fn, shape, x.dtype)
                code, report, after, _ = fuse_broadcast.checked_candidate(before)
                self.assertEqual(code, 0, report)
                self.assertEqual(check_mlir.extract(after).steps,
                                 [broadcast([mid[i] for i in perm], expected)])
                np.testing.assert_array_equal(execute(before, x), execute(after, x), strict=True)

    def test_unsorted_broadcast_composition(self):
        before = module([2], [broadcast([3, 2], [1]), broadcast([2, 1, 3], [2, 0])])
        code, report, after, _ = fuse_broadcast.checked_candidate(before)
        self.assertEqual(code, 0, report)
        self.assertEqual(check_mlir.extract(after).steps, [broadcast([2, 1, 3], [0])])
        x = np.array([1, 7], dtype=np.int32)
        np.testing.assert_array_equal(execute(before, x), execute(after, x), strict=True)

    def test_all_injections_and_three_axis_permutations(self):
        # Equal extents ensure every wrong direction would still type-check.
        # Exercise the proposer separately on all 6 x 6 five-op paths.
        x = np.arange(4, dtype=np.int32).reshape(2, 2)
        for dims in permutations(range(3), 2):
            for perm in permutations(range(3)):
                with self.subTest(dims=dims, perm=perm):
                    before = module([2, 2], [
                        transpose([2, 2], [1, 0]),
                        broadcast([2]*3, list(dims)), transpose([2]*3, list(perm)),
                        broadcast([2]*4, [3, 0, 2]), transpose([2]*4, [2, 0, 3, 1]),
                    ])
                    after = fuse_broadcast.propose(before)
                    req = check_mlir.request(before, after)
                    self.assertEqual(len(req["after"]), 1)
                    result = invoke(req, "--limit", "0")
                    self.assertEqual(result.returncode, 0, result)
                    np.testing.assert_array_equal(run_reference(before, x), run_reference(after, x))

    def refusal(self, text, expected, status, *flags):
        # Exercise exactly the CLI's stdout/stderr behavior, including fault injection.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "case.mlir"
            path.write_text(text)
            stdout, stderr = StringIO(), StringIO()
            with patch.object(sys, "argv", ["fuse_broadcast.py", str(path), *flags]), \
                    redirect_stdout(stdout), redirect_stderr(stderr):
                code = fuse_broadcast.main()
            self.assertEqual(path.read_text(), text)
            self.assertEqual(code, expected, stderr.getvalue())
            self.assertEqual(stdout.getvalue(), "")
            report = json.loads(stderr.getvalue())
            self.assertEqual(report["status"], status)
            self.assertNotIn("kernel_replay", report)
            return report

    def test_reject_bad_axis_attributes_and_nonlinear_ssa(self):
        text = source("broadcast_cycle").read_text()
        for invalid in [
            text.replace("[1, 2, 0]", "[1, 1, 0]"),
            text.replace("[1, 2, 0]", "[1, 2, 3]"),
            text.replace("[0, 1]", "[0, 0]"),
            text.replace("[0, 1]", "[0, -1]"),
            text.replace("[0, 1] :", "[0, 1] {test.extra = 1 : i32} :"),
            text.replace("jax.result_info", "jax.unknown"),
            text.replace("num_partitions = 1", "num_partitions = 2"),
            text.replace("return %1", "return %0"),
            text.replace("2x2xi32", "?x2xi32"),
            source("mask_after").read_text(),
            source("cycle_before").read_text(),
            module([2], [broadcast([3, 2], [1]), reshape(2, 3), transpose([3, 2], [1, 0])]),
        ]:
            with self.subTest(invalid=invalid):
                self.refusal(invalid, 2, "invalid")

    def test_wrong_inverse_still_type_checks(self):
        text = source("broadcast_cycle").read_text()
        wrong = module([2, 2], [broadcast([2, 2, 2], [1, 2])])
        with patch.object(fuse_broadcast, "propose", return_value=wrong):
            report = self.refusal(text, 1, "different", "--emit-lean")
        self.assertEqual(report["witness"]["output"]["index"], [0, 0, 1])
        self.assertEqual(report["witness"]["before_input"]["index"], [1, 0])
        self.assertEqual(report["witness"]["after_input"]["index"], [0, 1])

    def test_unknown_blocks_publication(self):
        before = module([2, 1, 3], [
            broadcast([2, 1, 3], [0, 1, 2]),
            transpose([1, 2, 3], [1, 0, 2]), reshape(6),
        ])
        alternate = module([2, 1, 3], [reshape(6)])
        with patch.object(fuse_broadcast, "propose", return_value=alternate):
            report = self.refusal(before, 3, "unknown", "--limit", "5")
            self.assertEqual(report["positions_checked"], 5)
            self.assertEqual(fuse_broadcast.checked_candidate(before, 6)[0], 0)

    def test_do_not_publish_without_successful_kernel_replay(self):
        original = subprocess.run
        text = source("broadcast_cycle").read_text()

        def faulty(args, **kwargs):
            if args[0] == "lake":
                return subprocess.CompletedProcess(args, 1, "", "replay failed")
            return original(args, **kwargs)

        with patch.object(subprocess, "run", side_effect=faulty):
            report = self.refusal(text, 2, "invalid")
        self.assertIn("kernel replay failed", report["error"])


if __name__ == "__main__":
    unittest.main()
