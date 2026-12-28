"""Whole-module validation and release tests for producer and compiler artifacts."""

from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from attention_cpu import difference
import attention_gate as gate
from attention_ir import Container, parse
from check_mlir import make_ir_context, stablehlo
from replay_attention import artifacts, fixture
from replay_qkv import CPU, lower
import replay_roundoff as roundoff
import rewrite_attention as cli


def example(name):
    return ROOT / "examples/attention" / f"{name}.mlir"


def checked(data):
    with make_ir_context() as ctx:
        parse(data, ctx)
    return data


def command(*args):
    stdout, stderr = StringIO(), StringIO()
    with patch.object(sys, "argv", ["rewrite_attention", *map(str, args)]), \
            redirect_stdout(stdout), redirect_stderr(stderr):
        code = cli.main()
    return code, stdout.getvalue(), json.loads(stderr.getvalue())


class WholeGraph(unittest.TestCase):
    def test_container_and_clearance(self):
        shapes = [(1, 6, 1, 8), (1, 2, 7, 8), (1, 2, 7, 8), (1, 1, 1, 7)]
        for kind, data in artifacts(shapes).items():
            with self.subTest(kind=kind):
                old = Container.detect(data)
                self.assertEqual(old.kind, kind)
                result = gate.validate(data, "grouped", allow_same_inputs=True)
                self.assertEqual(result.code, 0)
                self.assertEqual(Container.detect(result.output), old)
                self.assertEqual(Container.detect(result.intermediate), old)
                sites = result.report["stages"][1]["sites"]
                self.assertEqual([p["theorem"] for p in sites], ["SingleInputs", "SingleInputs"])
                if kind == "portable":
                    self.assertTrue(old.version)
                    self.assertEqual(sites[0]["precision"], "omitted")
                    with make_ir_context() as ctx:
                        _, mod, _ = parse(result.output, ctx)
                        changed = stablehlo.serialize_portable_artifact(mod, "1.12.0")
                    with self.assertRaisesRegex(ValueError, "version"):
                        gate.validate(data, "grouped", candidate=changed)
                else:
                    self.assertIn("DEFAULT", sites[0]["precision"])

    def test_two_sites_and_degenerate_head_orders(self):
        def chain(x):
            a = jnp.repeat(x, 3, 1).swapaxes(-1, -2)
            b = jnp.repeat(a, 1, 1).swapaxes(-1, -2)
            return a, b

        x = np.arange(40, dtype=np.int32).reshape(2, 1, 4, 5)
        source = lower(jax.jit(chain), x).encode()
        # A single head at the first site and a single repeat at the second
        # make interleaving indistinguishable from contiguous repetition.
        candidate = gate.propose(source, "hoist", tiled=True)
        checked = gate.validate(source, candidate=candidate)
        self.assertEqual(checked.code, 0)
        self.assertEqual([site["theorem"] for site in checked.report["stages"][0]["sites"]],
                         ["Correct", "Correct"])
        a, b = CPU(checked.output)(x)
        expected = np.repeat(x, 3, axis=1)
        np.testing.assert_array_equal(a, expected.swapaxes(-1, -2))
        np.testing.assert_array_equal(b, expected)

    def test_direct_dot_and_batch(self):
        def attend(q, k, v):
            def product(a, b):
                return lax.dot_general(a, jnp.repeat(b, 3, 1), (((3,), (2,)), ((0, 1), (0, 1))))
            return product(product(q, k), v)

        rng = np.random.default_rng(18)
        arrays = [rng.integers(-3, 4, size=shape).astype(np.float32)
                  for shape in ((2, 6, 4, 5), (2, 2, 5, 3), (2, 2, 3, 7))]
        before = lower(jax.jit(attend), *arrays).encode()
        result = gate.validate(before, "grouped", allow_same_inputs=True)
        self.assertIsNone(result.intermediate)
        self.assertEqual([item["rule"] for item in result.report["stages"][0]["sites"]], ["dot", "dot"])
        source, = CPU(before)(*arrays)
        candidate, = CPU(result.output)(*arrays)
        left, k, v = arrays
        np.testing.assert_array_equal(source, left @ np.repeat(k, 3, 1) @ np.repeat(v, 3, 1))
        np.testing.assert_array_equal(source, candidate)
        tiled = gate.propose(before, "group", tiled=True)
        bad = gate.validate(before, "grouped", candidate=tiled, allow_same_inputs=True)
        self.assertEqual(bad.code, 1)
        self.assertIsNone(bad.output)
        self.assertIn("rewrite.Mismatch", bad.proof)

    def test_context_including_boundary_operands_and_constants(self):
        source = example("source").read_bytes()
        original = example("hoist").read_bytes()
        for old, new in ((b"transpose %arg1", b"transpose %arg2"),
                         (b"stablehlo.add %", b"stablehlo.subtract %"),
                         (b"dense<0.000000e+00>", b"dense<1.000000e+00>"),
                         (b"applies stablehlo.maximum", b"applies stablehlo.minimum"),
                         (b"return %23", b"return %arg0"),
                         (b'jax.result_info = "result"', b'jax.result_info = "changed"')):
            with self.subTest(context=old):
                altered = checked(original.replace(old, new, 1))
                self.assertNotEqual(original, altered)
                with self.assertRaisesRegex(ValueError, "context"):
                    gate.validate(source, candidate=altered)

    def test_typed_context_survives_uninformative_printing(self):
        original = gate.context
        source = example("source").read_bytes()
        target = example("hoist").read_bytes()

        def hide(module, windows):
            original(module, windows)
            return b"masked"

        with patch.object(gate, "context", side_effect=hide):
            for old, new in ((b"0.000000e+00", b"-0.000000e+00"), (b"transpose %arg1", b"transpose %arg2")):
                altered = checked(target.replace(old, new, 1))
                with self.assertRaisesRegex(ValueError, "context"):
                    gate.validate(source, candidate=altered)

    def test_unsupported_attributes_and_axes(self):
        source = example("source").read_bytes()
        for changed in (source.replace(b"DEFAULT, DEFAULT", b"HIGH, HIGH"),
                        source.replace(b"DEFAULT, DEFAULT", b"DEFAULT"),
                        source.replace(b"attributes {mhlo", b"attributes {jax.uses_shape_polymorphism = true, mhlo"),
                        source.replace(b"stablehlo.add %5, %6 :", b"stablehlo.add %5, %6 {x.unknown = 1 : i32} :"),
                        source.replace(b"mhlo.num_replicas = 1", b"mhlo.num_replicas = 2")):
            self.assertNotEqual(source, changed)
            with self.assertRaises(ValueError):
                gate.validate(changed)
        target = example("grouped").read_bytes()
        missing = checked(target.replace(b", precision = [DEFAULT, DEFAULT]", b"", 1))
        with self.assertRaisesRegex(ValueError, "precision"):
            gate.validate(source, "grouped", candidate=missing)

        def transpose(x):
            return jnp.repeat(x, 3, 1).swapaxes(-1, -2)

        square = lower(jax.jit(transpose), np.zeros((2, 2, 4, 4), np.float32)).encode()
        invalid = checked(square.replace(b"[0, 1, 3, 2]", b"[0, 1, 2, 3]"))
        with self.assertRaisesRegex(ValueError, "transpose"):
            gate.validate(invalid)

    def test_shared_intermediates_and_bad_header(self):
        def shared(k):
            repeated = jnp.repeat(k, 3, 1)
            return repeated.swapaxes(-1, -2), repeated

        source = lower(jax.jit(shared), np.ones((1, 2, 3, 4), np.float32)).encode()
        with self.assertRaisesRegex(ValueError, "shared"):
            gate.validate(source)
        for invalid in (b"", b"ML\xefR\r", b"ML\xefR\rStableHLO_v999.0.0\0", b"ML\xefR\rUnknown\0"):
            with self.assertRaises(ValueError):
                Container.detect(invalid)

    def test_reparse_and_gated_release(self):
        original = example("source")
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "out"
            args = (original, "--out", folder)
            with patch.object(gate, "propose", return_value=example("tiled").read_bytes()):
                code, output, report = command(*args)
                self.assertEqual((code, output, report["status"]), (1, "", "local_counterexample"))
                self.assertFalse(folder.exists())
            with patch.object(gate, "require_kernel", side_effect=ValueError("kernel refused")):
                self.assertEqual(command(*args)[0], 2)
                self.assertFalse(folder.exists())
            code, _, report = command(*args, "--mode", "grouped")
            self.assertEqual((code, report["status"]), (3, "withheld"))
            self.assertFalse(folder.exists())
            code, proof, _ = command(original, "--candidate", example("tiled"), "--emit-lean")
            self.assertEqual(code, 1)
            self.assertEqual(proof, example("tiled").with_suffix(".lean").read_text())
            code, _, report = command(*args, "--candidate", example("hoist"))
            self.assertEqual(code, 0)
            self.assertEqual((folder / "optimized.mlir").read_bytes(), example("hoist").read_bytes())
            self.assertEqual(json.loads((folder / "report.json").read_text()), report)
            self.assertEqual(command(*args)[0], 2)

    def test_bfloat16_and_i64_inputs(self):
        def repeat_key(k, index):
            return jnp.repeat(k, 3, 1).swapaxes(-1, -2), index

        x = np.arange(48, dtype=np.float32).reshape(1, 2, 4, 6).astype(jnp.bfloat16)
        i = np.array([-(2**63), 2**63 - 1], np.int64)
        with jax.enable_x64():
            source = lower(jax.jit(repeat_key), x, i).encode()
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "input.mlir").write_bytes(source)
            np.savez(base / "inputs.npz", arg0=x.view(np.uint16), arg1=i)
            code, _, report = command(base / "input.mlir", "--check", "--inputs", base / "inputs.npz")
            self.assertEqual(code, 0, report)
            a, b = report["execution"]["outputs"]["xla"]
            expected = repeat_key(x, i)[0]
            self.assertEqual(a["after_sha256"], gate.digest(np.asarray(expected).tobytes()))
            self.assertEqual(b["after_sha256"], gate.digest(i.tobytes()))

    def test_roundoff_control_tracks_actual_backend_decision(self):
        stored = ROOT / "examples/attention/roundoff"
        arrays = roundoff.fixture()
        proof = roundoff.certificate(*arrays[:2])
        self.assertEqual((stored / "score.lean").read_text(), proof)
        wrong = arrays[1].copy()
        wrong[0, 0, 0, 1] = 2
        with self.assertRaisesRegex(ValueError, "kernel replay"):
            roundoff.certificate(arrays[0], wrong)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "operands.npz"
            np.savez(path, **{f"arg{i}": x for i, x in enumerate(arrays)})
            output = Path(tmp) / "result"
            code, _, report = command(stored / "source.mlir", "--inputs", path, "--out", output)
            # Optimized accumulation orders vary across host CPUs.
            self.assertIn(code, (0, 4), report)
            self.assertEqual(code == 0, report["execution"]["equal_bytes"])
            self.assertEqual(code == 0, output.exists())
            self.assertEqual(report["stages"][0]["sites"][0]["theorem"], "Correct")

    def test_runtime_difference_is_not_silently_published(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "out"
            inputs = Path(tmp) / "inputs.npz"
            args = (example("source"), "--out", folder, "--inputs", inputs)
            np.savez(inputs, arg0=np.array(0, np.int32))
            self.assertEqual(command(*args)[0], 2)
            self.assertFalse(folder.exists())
            np.savez(inputs, **{f"arg{i}": x for i, x in enumerate(fixture())})
            with patch.object(cli, "compare", return_value={"equal_bytes": False}):
                code, _, report = command(*args)
                self.assertEqual((code, report["status"]), (4, "runtime_difference"))
                self.assertFalse(folder.exists())
                self.assertEqual(command(*args, "--record-differences")[0], 0)
                self.assertTrue((folder / "optimized.mlir").is_file())
        a, b = np.array([0.0], np.float32), np.array([-0.0], np.float32)
        self.assertEqual(difference(a, b)["changed"], 1)
        i = np.array([-(2**63), 2**63 - 1], np.int64)
        self.assertEqual(difference(i, i[::-1])["max_abs_finite"], 2**64-1)


if __name__ == "__main__":
    unittest.main()
