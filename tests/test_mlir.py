"""Optional JAX lowering, SSA import and CPU checks for real StableHLO text."""

import json
from pathlib import Path
import subprocess
import sys
import unittest

import jax
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import stablehlo
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import check_mlir
import export_examples as examples


def read(name):
    return (ROOT / f"examples/mlir/{name}.mlir").read_text()


def run(name, *flags):
    return subprocess.run(
        [sys.executable, ROOT / "tools/check_mlir.py", *flags,
         ROOT / f"examples/mlir/{name}_before.mlir",
         ROOT / f"examples/mlir/{name}_after.mlir"],
        text=True, capture_output=True, timeout=30,
    )


class Mlir(unittest.TestCase):
    def test_fixtures_come_from_jax(self):
        self.assertEqual(stablehlo.get_current_version(), "1.13.5")
        for name, generated in examples.examples():
            self.assertEqual(check_mlir.extract(generated), check_mlir.extract(read(name)))
        for name, source in [("mask", "attention"), ("cycle", "cycle"),
                             ("qkt", "qkt"), ("qkt_wrong", "qkt-wrong")]:
            got = check_mlir.request(read(f"{name}_before"), read(f"{name}_after"))
            self.assertEqual(got, json.loads((ROOT / f"examples/{source}.json").read_text()))

    def test_cli_on_jax_modules(self):
        for name, code in [("mask", 0), ("cycle", 1)]:
            run_result = run(name, "--limit", "0")
            self.assertEqual(run_result.returncode, code, run_result)
            self.assertEqual(json.loads(run_result.stdout)["status"], ["equivalent", "different"][code])

    def test_dot_on_jax_modules(self):
        for name, code in [("qkt", 0), ("qkt_wrong", 1)]:
            run_result = run(name, "--limit", "0")
            self.assertEqual(run_result.returncode, code, run_result)
            status = json.loads(run_result.stdout)["status"]
            self.assertEqual(status, ["same_inputs", "operand_mismatch"][code])

    def test_dot_reject_precision_change(self):
        before = read("qkt_before")
        after = read("qkt_after").replace("DEFAULT", "HIGHEST")
        with self.assertRaisesRegex(ValueError, "precision_config changed"):
            check_mlir.request(before, after)

    def test_dot_requires_two_explicit_precision_entries(self):
        for config in ("[HIGHEST]", "[]"):
            text = read("qkt_wrong_before").replace("[DEFAULT, DEFAULT]", config)
            with self.subTest(config=config), self.assertRaisesRegex(ValueError, "one entry per operand"):
                check_mlir.extract(text)
        # An omitted optional field continues to use the dialect default.
        default = read("qkt_before").replace(", precision = [DEFAULT, DEFAULT]", "")
        self.assertIsInstance(check_mlir.extract(default), check_mlir.DotFunction)

    def test_cpu_execution(self):
        # The 2^31-element example is lowered abstractly. Execute a smaller instance.
        x = np.arange(49, dtype=np.float16).reshape(7, 7)
        np.testing.assert_array_equal(jax.jit(examples.mask_before)(x), jax.jit(examples.mask_after)(x))
        pulse = np.zeros((2, 2, 2), dtype=np.int32)
        pulse[1, 0, 0] = 1
        self.assertEqual(int(jax.jit(examples.cycle_before)(pulse)[0, 1, 0]), 1)
        self.assertEqual(int(jax.jit(examples.cycle_after)(pulse)[0, 1, 0]), 0)

    def test_reject_unsupported_or_non_linear_modules(self):
        identity = read("cycle_after")
        cube = read("cycle_before")
        bad_cases = [
            "this is not MLIR",
            identity.replace("2x2x2xi32", "?x2x2xi32"),
            identity.replace("@main", "@wrong"),
            identity.replace("public", "private"),
            identity.replace("num_replicas = 1", "num_replicas = 2"),
            identity.replace("jax.result_info", "jax.other_metadata"),
            cube.replace("transpose %0", "transpose %arg0"),
            cube.replace("return %1", "return %0"),
            cube.replace("[1, 2, 0]", "[1, 1, 0]"),
            "module {func.func @main(%x: tensor<f32>) -> tensor<f32> {"
            " %r = stablehlo.negate %x : tensor<f32> return %r : tensor<f32> }}",
            "module {func.func @main(%x: tensor<f32>,%y: tensor<f32>) -> tensor<f32> {"
            " return %x : tensor<f32> }}",
        ]
        for module in bad_cases:
            with self.subTest(module=module), self.assertRaises((ValueError, ir.MLIRError)):
                check_mlir.extract(module)

    def test_reject_mismatched_signatures(self):
        lhs = read("cycle_after")
        for rhs in [lhs.replace("i32>", "f32>"), lhs.replace("2x2x2x", "4x2x")]:
            with self.assertRaisesRegex(ValueError, "signatures differ"):
                check_mlir.request(lhs, rhs)


if __name__ == "__main__":
    unittest.main()
