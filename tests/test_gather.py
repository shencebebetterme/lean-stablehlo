"""Adversarial MLIR, ABI, proof and data binding tests for gather elimination."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from jax import export
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from attention_ir import Container
from check_mlir import make_ir_context, ir
import fuse_gather as cli
import gather_gate as gate
import gather_ir
import gather_pairs
from replay_gather import fixture
from replay_qkv import lower


def command(*args):
    stdout, stderr = StringIO(), StringIO()
    with patch.object(sys, "argv", ["fuse_gather", *map(str, args)]), \
            redirect_stdout(stdout), redirect_stderr(stderr):
        code = cli.main()
    return code, stdout.getvalue(), json.loads(stderr.getvalue())


def checked(data):
    with make_ir_context():
        assert ir.Module.parse(data).operation.verify()
    return data


class Gather(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.weights, cls.x, cls.z = fixture()
        cls.plan = gate.Plan.check(cls.data)
        cls.good = gate.bind(cls.plan, cls.weights)
        cls.bank, cls.sums = gate.read_arrays(cls.good.payload, ("bank", "sums"))

    def test_inverse_three_cycle_and_sums(self):
        self.assertEqual(self.bank.tolist(), [[3, 1, 2, 4], [-3, -1, -2, -4], [1, 127, -128, 0]])
        self.assertEqual(self.sums.tolist(), [10, -10, 0])
        self.assertEqual(self.plan.spec.starts, (0, 2))
        report = cli.execute(self.plan, self.weights, self.good.payload, (self.x, self.z), "xla")
        self.assertTrue(report["equal_bytes"])
        self.assertEqual(self.data.count(b"stablehlo.dot_general"), 2)
        self.assertEqual(self.plan.after.count(b"stablehlo.dot_general"), 1)
        self.assertNotIn(b"stablehlo.gather", self.plan.after)
        self.assertNotIn(b"stablehlo.reduce", self.plan.after)

    def test_other_shapes_and_containers(self):
        rng = np.random.default_rng(540)
        for frame, widths, p, kind in (((1, 1), (3,), (0,), "text"),
                                      ((2, 3), (4, 2, 2), (2, 0, 3, 1), "bytecode"),
                                      ((2, 1), (1, 2), (0, 3, 1, 2), "portable")):
            with self.subTest(frame=frame, widths=widths, kind=kind):
                x = rng.integers(0, 256, (*frame, len(p)), np.uint8)
                w = tuple(rng.integers(-128, 128, (n, len(p)), np.int8) for n in widths)
                fn = gate.producer(p)
                args = x, self.z, *w
                if kind == "portable":
                    before = export.export(fn)(*args).mlir_module_serialized
                else:
                    with make_ir_context() as ctx:
                        _, module, _ = gather_ir.read(lower(fn, *args).encode(), ctx)
                        before = Container(kind).encode(module)
                plan = gate.Plan.check(before)
                self.assertEqual(Container.detect(plan.after), Container.detect(before))
                self.assertEqual(plan.spec.widths, widths)
                self.assertEqual(plan.spec.indices, p)
                payload = gate.bind(plan, w).payload
                for z in (0, 255):
                    report = cli.execute(plan, w, payload, (x, np.array(z, np.uint8)), "xla")
                    self.assertTrue(report["equal_bytes"])
                if kind != "text":
                    with self.assertRaisesRegex(ValueError, "container"):
                        gather_ir.inspect(before, gate.proposal(plan.spec))

    def test_invalid_sources_are_well_typed(self):
        for old, new in (
            (b"[1, 2, 0, 3]", b"[1, 2, 0, 1]"), (b"[1, 2, 0, 3]", b"[1, 2, 0, 4]"),
            (b"[1, 2, 0, 3]", b"[1, 2, 0, -1]"), (b"false", b"true"),
            (b"start_index_map = [2]", b"start_index_map = [1]"),
            (b"dense<128> : tensor<i16>", b"dense<127> : tensor<i16>"),
            (b"dense<128> : tensor<i32>", b"dense<129> : tensor<i32>"),
            (b"dense<0> : tensor<i32>", b"dense<1> : tensor<i32>"),
            (b"applies stablehlo.add", b"applies stablehlo.maximum"),
            (b", precision = [DEFAULT, DEFAULT]", b""),
            (b"stablehlo.subtract %c_1, %6", b"stablehlo.subtract %6, %c_1"),
            (b"stablehlo.multiply %11, %10", b"stablehlo.multiply %11, %11"),
            (b"stablehlo.convert %1 :", b"stablehlo.convert %arg0 :"),
            (b"stablehlo.add %8, %14", b"stablehlo.add %8, %8"),
        ):
            with self.subTest(old=old, new=new):
                bad = checked(self.data.replace(old, new, 1))
                self.assertNotEqual(self.data, bad)
                with self.assertRaises(ValueError):
                    gather_ir.inspect(bad)

    def test_target_semantics_metadata_and_extra_ops(self):
        data = self.plan.after
        for old, new in (
            (b"0:3, 2:3", b"0:3, 0:1"), (b"0:3, 0:2", b"0:3, 1:3"),
            (b"stablehlo.multiply %7, %arg3", b"stablehlo.multiply %7, %7"),
            (b"stablehlo.add %4, %10", b"stablehlo.add %10, %10"),
            (b"dense<128>", b"dense<127>"),
            (b", precision = [DEFAULT, DEFAULT]", b""),
            (b"result[1]", b"result[0]"),
            (b"    return ", b"    %unused = stablehlo.constant dense<0> : tensor<i32>\n    return "),
        ):
            with self.subTest(old=old):
                bad = checked(data.replace(old, new, 1))
                self.assertNotEqual(data, bad)
                with self.assertRaises(ValueError):
                    gather_ir.inspect(self.data, bad)
        for old, new in ((b"DEFAULT", b"HIGH"), (b"mhlo.num_replicas", b"extra.num_replicas")):
            with self.assertRaises(ValueError):
                gather_ir.inspect(self.data, data.replace(old, new))

    def test_pulse_bad_last_byte_and_wrong_sum(self):
        bank = self.bank.copy()
        bank[-1, -1] = -128
        denied = gate.bind(self.plan, self.weights, gate.archive(bank, self.sums))
        self.assertIsNone(denied.payload)
        self.assertEqual(denied.report["witness"], {"kind": "weight", "zero": 128, "source_k": 3,
                         "activation_k": 3, "packed_row": 2, "port": 1, "channel": 0, "old": 0, "new": -128})
        for value in (-(2**31), 2**31-1):
            sums = self.sums.copy()
            sums[1] = value
            denied = gate.bind(self.plan, self.weights, gate.archive(self.bank, sums))
            self.assertIsNone(denied.payload)
            self.assertEqual(denied.report["witness"]["new"], value)
            self.assertIn("rewrite.WrongTotal", denied.proof)

    def test_native_rechecks_table_and_slice_map(self):
        args = (np.concatenate(self.weights).tobytes(), self.bank.tobytes(), self.sums.astype("<i4").tobytes())
        self.assertTrue(gate.native(self.plan.request, *args))
        for key, bad in (("indices", [2, 0, 1, 3]), ("indices", [1, 2, 3]), ("swaps", []), ("starts", [0, 1])):
            request = {**self.plan.request, key: bad}
            self.assertFalse(gate.native(request, *args))

    def test_wrong_payload_abi(self):
        for bad in (gate.archive(self.bank.T, self.sums), gate.archive(self.bank.astype(np.uint8), self.sums),
                    gate.archive(self.bank, self.sums.astype(np.int64)), gate.archive(self.bank, self.sums[:-1])):
            with self.assertRaisesRegex(ValueError, "ABI"):
                gate.bind(self.plan, self.weights, bad)
        with self.assertRaises(ValueError):
            gate.bind(self.plan, self.weights[::-1])
        for args in ((self.x.astype(np.int8), self.z), (self.x, self.z.reshape(1))):
            with self.assertRaises(ValueError):
                cli.execute(self.plan, self.weights, self.good.payload, args, "xla")

    def test_every_coefficient_pair(self):
        domain = np.arange(-128, 128, dtype=np.int8)
        rows = np.stack((np.repeat(domain, 256), np.tile(domain, 256)), axis=1)
        x = np.zeros((1, 1, 2), np.uint8)
        before = lower(gate.producer((0, 1)), x, self.z, rows).encode()
        plan = gate.Plan.check(before)
        for mode, count, probe in (("raw", 16257, -65280), ("centered", 1, 32768)):
            report = gather_pairs.audit(plan, rows, mode)
            self.assertFalse(report["native_accepted"])
            self.assertEqual(report["unsafe_pairs"], count)
            self.assertEqual(report["first"]["exact"], probe)
            self.assertIn("Lanes.witness", gather_pairs.counterexample(report))
            safe = np.full_like(rows, 64)
            self.assertTrue(gather_pairs.audit(plan, safe, mode)["native_accepted"])
        odd = gate.Plan.check(lower(gate.producer((0,)), x[..., :1], self.z, rows[:, :1]).encode())
        with self.assertRaisesRegex(ValueError, "even K"):
            gather_pairs.audit(odd, rows[:, :1], "raw")

    def test_pair_guard_distinguishes_raw_and_centered_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src = root / "source.mlir"
            # Placement v[p[i]] = w[i] makes the first packed pair [-7, -127].
            w = np.array([[-127, 6, -7, 0], [0, 0, 0, 0]], np.int8)
            src.write_bytes(self.data)
            np.savez(root / "weights.npz", w0=w, w1=self.weights[1])
            base = src, "--weights", root / "weights.npz"
            code, _, report = command(*base, "--pair-guard", "raw", "--out", root / "blocked")
            self.assertEqual(code, 3)
            self.assertEqual(report["status"], "unsafe_pair")
            self.assertEqual(report["pair_guard"]["first"]["weights"], [-7, -127])
            self.assertFalse((root / "blocked").exists())
            code, proof, _ = command(*base, "--pair-guard", "raw", "--emit-lean")
            self.assertEqual(code, 3)
            self.assertIn("Lanes.witness", proof)
            code, proof, report = command(*base, "--pair-guard", "centered", "--emit-lean")
            self.assertEqual(code, 0)
            self.assertEqual(report["pair_guard"]["unsafe_pairs"], 0)
            self.assertIn("rewrite.Guarded", proof)

    def test_cli_publication(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "source.mlir").write_bytes(self.data)
            np.savez(root / "weights.npz", w0=self.weights[0], w1=self.weights[1])
            np.savez(root / "inputs.npz", activation=self.x, zero=self.z)
            base = root / "source.mlir", "--weights", root / "weights.npz"
            out = root / "checked"
            run = "--inputs", root / "inputs.npz"
            code, _, report = command(*base, *run, "--out", out)
            self.assertEqual(code, 0)
            self.assertTrue(report["execution"]["equal_bytes"])
            self.assertEqual((out / "packed.npz").read_bytes(), self.good.payload)
            self.assertTrue((out / "xla_packed.hlo").is_file())
            self.assertEqual(command(*base, "--out", out)[0], 2)
            self.assertEqual(command(*base, "--candidate", out, "--check")[0], 0)
            dest = root / "blocked"
            with patch.object(gate, "require_kernel", side_effect=ValueError("no kernel")):
                self.assertEqual(command(*base, "--out", dest)[0], 2)
            with patch.object(gate, "native", return_value=False):
                self.assertEqual(command(*base, "--out", dest)[0], 2)
            with patch.object(cli, "execute", return_value={"equal_bytes": False}):
                self.assertEqual(command(*base, "--out", dest, *run)[0], 4)
            (out / "packed.npz").write_bytes(gate.archive(np.concatenate(self.weights), self.sums))
            code, _, report = command(*base, "--candidate", out, "--out", dest, *run)
            self.assertEqual(code, 1)
            self.assertEqual(report["status"], "local_counterexample")
            self.assertNotIn("execution", report)
            code, proof, _ = command(*base, "--candidate", out, "--emit-lean")
            self.assertEqual(code, 1)
            self.assertIn("rewrite.Mismatch", proof)
            self.assertFalse(dest.exists())


if __name__ == "__main__":
    unittest.main()
