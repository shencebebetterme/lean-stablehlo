"""Check the release boundary using both generated and independently lowered targets."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from jax import lax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from check_mlir import ir, make_ir_context
import reduce_mlir
from replay_mask import execute
from replay_reduce import calibration, examples, lower, source_function
import split_reduce


def fixture(name):
    return ROOT / f"examples/mlir/reduce_{name}.mlir"


def cli(*args):
    return subprocess.run([sys.executable, ROOT / "tools/split_reduce.py", *args],
                          capture_output=True, text=True, timeout=150)


def verified(text):
    with make_ir_context():
        if not ir.Module.parse(text).operation.verify():
            raise AssertionError("test case must pass ordinary MLIR verification")
    return text


class SplitReduce(unittest.TestCase):
    def test_fixtures_are_current_jax_lowerings(self):
        for name, text in examples():
            self.assertEqual(text, fixture(name).read_text())

    def test_large_generated_and_independently_lowered(self):
        path = fixture("calibration")
        original = path.read_text()
        run = cli(path)
        self.assertEqual(run.returncode, 0, run)
        report = json.loads(run.stderr)
        self.assertTrue(report["kernel_replay"])
        self.assertEqual(report["merge_tree"], [[0, 1], [2, 3]])
        self.assertEqual(report["concatenated_elements"], 2**31)
        self.assertEqual(report["partial_elements"], 512)
        self.assertNotIn("stablehlo.concatenate", run.stdout)
        self.assertEqual(run.stdout.count("stablehlo.reduce"), 4)
        self.assertEqual(run.stdout.count("stablehlo.convert"), 4)
        self.assertEqual(run.stdout.count("stablehlo.constant"), 1)
        independent = cli(path, "--candidate", fixture("local_calibration"), "--emit-lean")
        self.assertEqual(independent.returncode, 0, independent)
        self.assertEqual(json.loads(independent.stderr), report)
        self.assertEqual(independent.stdout, (ROOT / "examples/Calibration.lean").read_text())
        self.assertIn("theorem checked : rewrite.Correct", independent.stdout)
        self.assertIn("joined := [16777216, 128]", independent.stdout)
        self.assertIn("(.merge (.arg 2) (.arg 3))", independent.stdout)
        self.assertEqual(path.read_text(), original)

    def test_independent_target_can_choose_another_association(self):
        def left(a, b, c, d):
            def total(x):
                return jnp.sum(x, axis=0, dtype=jnp.int32)

            return ((total(a) + total(b)) + total(c)) + total(d)

        xs = [np.array([[i, -1]], dtype=np.int8) for i in [-128, 127, -37, 9]]
        before, target = [lower(fn, [1] * 4, [2], np.int8) for fn in (calibration, left)]
        report, after, proof = split_reduce.checked_candidate(before, target)
        self.assertEqual(report["merge_depth"], 3)
        self.assertEqual(after, target)
        self.assertIn("(.merge (.merge (.merge (.arg 0) (.arg 1)) (.arg 2)) (.arg 3))", proof)
        np.testing.assert_array_equal(execute(before, *xs), execute(after, *xs), strict=True)

    def test_reject_unbounded_sum_and_narrow_addition(self):
        too_many = lower(calibration, [2**24, 1], [5], np.int8)
        with self.assertRaisesRegex(ValueError, "safety bound"):
            split_reduce.checked_candidate(too_many)
        plain = lower(calibration, [2, 3], [2], np.int32)
        with self.assertRaisesRegex(ValueError, "unsupported reduction"):
            split_reduce.checked_candidate(plain)
        narrow = lower(lambda a, b: jnp.sum(jnp.concatenate((a, b)), axis=0, dtype=jnp.int8),
                       [2, 3], [2], np.int8)
        with self.assertRaises(ValueError):
            split_reduce.checked_candidate(narrow)

    def test_no_output_for_float(self):
        for args in ((), ("--emit-lean", "--candidate", fixture("float_parts"))):
            run = cli(fixture("float_join"), *args)
            self.assertEqual(run.returncode, 2, run)
            self.assertEqual(run.stdout, "")
            self.assertIn("Floating", json.loads(run.stderr)["error"])

    def test_axis_checks_are_independent_of_equal_extents(self):
        # Both variants return [2]. Shapes alone do not identify either axis.
        for cat, dim in [(1, 1), (0, 1)]:
            def fn(a, b):
                x = lax.concatenate((a, b), cat)
                return lax.reduce(x, jnp.int32(-(2**31)), lax.max, (dim,))

            rows = [2, 2] if cat else [1, 1]
            before = lower(fn, rows, [2], np.int32)
            with self.subTest(cat=cat), self.assertRaisesRegex(ValueError, "dimension 0"):
                reduce_mlir.source(verified(before))

    def test_bad_unit_wrong_operator_and_ssa(self):
        text = fixture("calibration").read_text()
        for changed in [
            text.replace("dense<0>", "dense<1>"),
            text.replace("applies stablehlo.add", "applies stablehlo.multiply"),
            text.replace("concatenate %arg0, %arg1", "concatenate %arg1, %arg0"),
            text.replace("concatenate %arg0, %arg1", "concatenate %arg0, %arg0"),
            text.replace("jax.result_info", "different.metadata"),
            text.replace("num_partitions = 1", "num_partitions = 2"),
        ]:
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                reduce_mlir.source(verified(changed))
        for kind, dtype, unit in [
            ("anyI1", np.bool_, "false"), ("allI1", np.bool_, "true"),
            ("maxI32", np.int32, "-2147483648"), ("minI32", np.int32, "2147483647"),
        ]:
            graph = lower(source_function(kind), [2, 1], [3], dtype)
            wrong = {"true": "false", "false": "true"}.get(unit, "0")
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "requires the unit"):
                reduce_mlir.source(verified(graph.replace(f"dense<{unit}>", f"dense<{wrong}>")))

    def test_inspect_the_reducer_region_and_its_return(self):
        with make_ir_context():
            mod = ir.Module.parse(fixture("calibration").read_text())
            text = mod.operation.get_asm(print_generic_op_form=True)
        reduce_mlir.source(text)
        for changed in [
            text.replace('"stablehlo.add"(%arg4, %arg5)', '"stablehlo.add"(%arg4, %arg4)'),
            text.replace('"stablehlo.add"(%arg4, %arg5)', '"stablehlo.add"(%arg4, %2)'),
            text.replace('"stablehlo.add"', '"stablehlo.subtract"'),
            text.replace('"stablehlo.return"(%4)', '"stablehlo.return"(%arg4)'),
            text.replace('(%arg4, %arg5) :', '(%arg4, %arg5) {extra.flag = true} :'),
        ]:
            self.assertNotEqual(changed, text)
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                reduce_mlir.source(verified(changed))

    def test_candidate_must_use_each_input_once_and_preserve_order_and_body(self):
        text = fixture("calibration").read_text()
        after = fixture("local_calibration").read_text()
        for changed in [
            after.replace("convert %arg2", "convert %arg0"),
            after.replace("add %1, %3", "add %3, %1"),
            after.replace("add %1, %3", "add %1, %1"),
            after.replace("applies stablehlo.add", "applies stablehlo.maximum", 1),
            after.replace("stablehlo.add %1, %3", "stablehlo.maximum %1, %3"),
            after.replace("dense<0>", "dense<1>", 1),
            after.replace("return %10", "return %4"),
            after.replace("4194304x128", "4194305x128"),
        ]:
            self.assertNotEqual(after, changed)
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                split_reduce.checked_candidate(text, verified(changed))

    def test_injected_faults_publish_nothing(self):
        def command():
            stdout, stderr = StringIO(), StringIO()
            argv = ["split_reduce.py", str(fixture("calibration"))]
            with patch.object(sys, "argv", argv), redirect_stdout(stdout), redirect_stderr(stderr):
                status = split_reduce.main()
            self.assertEqual(status, 2, stderr.getvalue())
            self.assertEqual(stdout.getvalue(), "")
            return json.loads(stderr.getvalue())["error"]

        wrong_order = fixture("local_calibration").read_text().replace("add %1, %3", "add %3, %1")
        with patch.object(split_reduce, "propose", return_value=wrong_order):
            self.assertIn("shard order", command())
        with patch.object(split_reduce, "replay", side_effect=ValueError("kernel failure")):
            self.assertIn("kernel failure", command())

    def test_kernel_rejects_a_false_literal_even_if_the_profile_were_misclassified(self):
        src = reduce_mlir.source(fixture("calibration").read_text())
        proof = split_reduce.certificate(src, ((0, 1), (2, 2)))
        with self.assertRaisesRegex(ValueError, "kernel replay failed"):
            split_reduce.replay(proof, "Correct")


if __name__ == "__main__":
    unittest.main()
