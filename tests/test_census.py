"""Translation validation, compiled saturation, byte binding and automatic repair."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from attention_cpu import compile_cpu
from attention_ir import Container
from check_mlir import ir, make_ir_context
from gather_gate import Plan, archive, producer
from gather_ir import read
import lower_pairs
from narrow_gate import Banks, Program
import narrow_ir
from pair_census import probes
from replay_gather import fixture
from replay_qkv import compare, interpret, lower


def command(*args):
    stdout, stderr = StringIO(), StringIO()
    with patch.object(sys, "argv", ["lower_pairs", *map(str, args)]), \
            redirect_stdout(stdout), redirect_stderr(stderr):
        code = lower_pairs.main()
    return code, stdout.getvalue(), json.loads(stderr.getvalue())


class PairCensus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.weights, cls.x, cls.z = fixture()
        cls.plan = Plan.check(cls.data)
        cls.packed = Program.check(cls.plan, "packed")
        cls.ordered = Program.check(cls.plan, "ordered")
        cls.decoder = Program.decoder(cls.plan)

    def test_snapshots_and_interpreter(self):
        banks = Banks.check(self.plan, self.weights)
        self.assertEqual(banks.choose("auto"), "packed")
        for p in (self.packed, self.ordered, self.decoder):
            root = ROOT / "examples/census"
            self.assertEqual(p.data, (root / f"{p.layout}.mlir").read_bytes())
            self.assertEqual(p.proof, (root / f"{p.layout}.lean").read_text())
            if p.layout != "decoder":
                args = self.x, self.z, *banks.parameters(p.layout)
                compare(interpret(p.data, *args), interpret(self.data, self.x, self.z, *self.weights))
        x = np.full((1, 3, 3), 12345, np.int32)
        x[0, -1] = [-(2**31), 2**31-1, -12342]
        expected = ((-2 * x[:, -1].astype(np.int64)) % 255).astype(np.int32)
        compare(interpret(self.decoder.data, x), (expected,))
        compare(compile_cpu(self.decoder.data, "xla")(x), (expected,))

    def mutation(self, src, changes, verify):
        for old, new in changes:
            with self.subTest(from_bytes=old, to_bytes=new):
                bad = src.replace(old, new, 1)
                self.assertNotEqual(src, bad)
                with make_ir_context():
                    self.assertTrue(ir.Module.parse(bad).operation.verify())
                with self.assertRaises(ValueError):
                    verify(bad, self.plan.spec)

    def test_well_typed_projection_faults(self):
        self.mutation(self.ordered.data, (
            (b"[1, 2, 0, 3]", b"[2, 0, 1, 3]"),
            (b"0:3, 1:4:2", b"0:3, 0:4:2"),
            (b"[0:3, 1:4:2]", b"[0:3, 0:4:2]"),
            (b"dense<-32768>", b"dense<-32767>"),
            (b"dense<32767>", b"dense<32768>"),
            (b"dense<0>", b"dense<1>"),
            (b"stablehlo.add %8, %15", b"stablehlo.add %8, %8"),
            (b"stablehlo.clamp %17, %16, %18", b"stablehlo.clamp %18, %16, %17"),
            (b"applies stablehlo.add", b"applies stablehlo.maximum"),
            (b"stablehlo.subtract %22, %26", b"stablehlo.subtract %26, %22"),
            (b"stablehlo.multiply %24, %arg3", b"stablehlo.multiply %24, %24"),
            (b"0:3, 2:3", b"0:3, 1:2"),
            (b"result[1]", b"result[0]"),
            (b"    return ", b"    %unused = stablehlo.constant dense<0> : tensor<i32>\n    return "),
        ), narrow_ir.inspect)
        with self.assertRaisesRegex(ValueError, "different layout"):
            Program.check(self.plan, "packed", self.ordered.data)
        with self.assertRaises(ValueError):
            narrow_ir.inspect(self.plan.after, self.plan.spec)

    def test_well_typed_decoder_faults(self):
        self.mutation(self.decoder.data, (
            (b"dense<255>", b"dense<254>"),
            (b"dense<510>", b"dense<255>"),
            (b"dense<2>", b"dense<3>"),
            (b"stablehlo.remainder %arg0, %0", b"stablehlo.remainder %0, %arg0"),
            (b"stablehlo.multiply %3, %1", b"stablehlo.multiply %3, %arg0"),
            (b"stablehlo.subtract %2, %4", b"stablehlo.add %2, %4"),
            (b"2:3, 0:3", b"1:2, 0:3"),
            (b"applies stablehlo.add", b"applies stablehlo.minimum"),
        ), narrow_ir.inspect_decoder)

    def test_bytecode_minimum_depth_and_odd_refusal(self):
        w = np.array([[127, -128]], np.int8)
        x = np.array([[[255, 0]]], np.uint8)
        before = lower(producer((1, 0)), x, self.z, w).encode()
        with make_ir_context() as ctx:
            _, module, _ = read(before, ctx)
            plan = Plan.check(Container("bytecode").encode(module))
        banks = Banks.check(plan, (w,))
        p = Program.check(plan, "packed")
        self.assertEqual(Container.detect(p.data).kind, "bytecode")
        report = lower_pairs.execute(plan, (w,), p, banks.release(p.layout)[0], (x, self.z), "xla", None)
        self.assertTrue(report["equal_bytes"])
        with self.assertRaisesRegex(ValueError, "census frame"):
            narrow_ir.inspect_decoder(self.decoder.data, plan.spec)
        odd = Plan.check(lower(producer((0,)), x[:, :, :1], self.z, w[:, :1]).encode())
        with self.assertRaisesRegex(ValueError, "even K"):
            Banks.check(odd, (w[:, :1],))

    def test_refuse_repair_and_revalidate_candidate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, params = root / "src.mlir", root / "w.npz"
            inputs, out = root / "inputs.npz", root / "bundle"
            source.write_bytes(self.data)
            np.savez(inputs, activation=self.x, zero=self.z)
            np.savez(params, w0=self.weights[0], w1=np.array([[127, -128, 2, 0]], np.int8))
            args = source, "--weights", params
            code, lean, report = command(*args, "--policy", "packed", "--emit-lean")
            self.assertEqual((code, report["status"]), (3, "unsafe_pair"))
            self.assertEqual(report["audits"]["packed"]["first"]["weights"], [2, 127])
            self.assertIn("theorem checked : ¬ Lanes.Fits", lean)
            code, _, report = command(*args, "--out", out, "--inputs", inputs)
            self.assertEqual((code, report["selected"]), (0, "ordered"))
            self.assertTrue(report["execution"]["equal_bytes"])
            self.assertEqual((out / "certificate.lean").read_text(), self.ordered.proof)
            check = *args, "--candidate", out, "--check"
            self.assertEqual(command(*check)[0], 0)
            target = out / "lowered.mlir"
            target.write_bytes(self.packed.data)
            self.assertEqual(command(*check)[0], 2)
            target.write_bytes(self.ordered.data)
            path = out / "parameters.npz"
            with np.load(path, allow_pickle=False) as data:
                bank, sums = data["bank"], data["sums"]
            for bad in (archive(bank, sums + 1), archive(bank[:, ::-1], sums), archive(bank, sums.astype(np.int64))):
                path.write_bytes(bad)
                self.assertEqual(command(*check)[0], 2)
            np.savez(params, w0=self.weights[0], w1=np.array([[127, 127, 127, 127]], np.int8))
            denied = root / "denied"
            code, _, report = command(*args, "--out", denied)
            self.assertEqual((code, report["rejected"]), (3, ["packed", "ordered"]))
            self.assertFalse(denied.exists())

    def test_real_qwen_templates_without_model_download(self):
        root = ROOT / "examples/census/qwen"
        plan = Plan.check((root / "source.mlir").read_bytes(), (root / "optimized.mlir").read_bytes())
        self.assertEqual((plan.spec.frame, plan.spec.depth, plan.spec.widths), ((1, 26), 896, (896,)))
        ordered = Program.check(plan, "ordered", (root / "ordered.mlir").read_bytes())
        self.assertEqual(ordered.proof, (root / "ordered.lean").read_text())
        self.assertEqual(narrow_ir.inspect((root / "packed.mlir").read_bytes(), plan.spec), "packed")
        probe = Plan.check((root / "probe_source.mlir").read_bytes())
        self.assertEqual(probe.spec.indices, plan.spec.indices)
        decoder = Program.decoder(probe, (root / "decoder.mlir").read_bytes())
        self.assertEqual(decoder.proof, (root / "decoder.lean").read_text())

    def test_every_possible_weight_pair_compiled(self):
        values = np.arange(-128, 128, dtype=np.int8)
        rows = np.stack((np.repeat(values, 256), np.tile(values, 256)), axis=1)
        x, z = probes(2)
        plan = Plan.check(lower(producer((0, 1)), x, z, rows).encode())
        banks = Banks.check(plan, (rows,))
        self.assertIsNone(banks.choose("auto"))
        with self.assertRaises(ValueError):
            banks.release("packed")
        # Exercise a refused template in the diagnostic, never release it.
        module = Program.check(plan, "packed")
        decoder = Program.decoder(plan)
        (y,) = compile_cpu(module.data, "xla")(x, z, *banks.parameters("packed"))
        (got,) = compile_cpu(decoder.data, "xla")(y)
        expected = (np.abs(rows.sum(axis=1)) > 128).astype(np.int32)
        self.assertEqual(expected.sum(), 16257)
        np.testing.assert_array_equal(got[0], expected)


if __name__ == "__main__":
    unittest.main()
