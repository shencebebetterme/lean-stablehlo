"""Exercise the ordered projection adapter on an entirely local ONNX fixture."""

from collections import defaultdict
from copy import deepcopy
from importlib.util import find_spec
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from gather_gate import Plan, certificate
from minilm_graph import exact, run, session
from qwen_gather import Suite, paired
from qwen_graph import Graph, Partition
from qwen_ordered import FAMILIES, ORDERED_SHA256, PREFIX, compare_weights, extract, load, orders, original_weights, rebuild


def fixture():
    """DQL and matrix groups using all four real family names and arities."""
    rng = np.random.default_rng(3293)
    nodes, constants = [], [numpy_helper.from_array(np.array(0, np.int8), "weight_zero")]
    value, depth = "x", 4
    tables = {}
    for (kind, suffixes), widths in zip(FAMILIES.items(), ((4, 2, 2), (4,), (3, 3), (4,)), strict=True):
        names = [f"{kind}_{port}" for port in ("a", "scale", "zero")]
        nodes.append(helper.make_node("DynamicQuantizeLinear", [value], names, name=kind + "_quant"))
        tables[depth] = np.roll(np.arange(depth, dtype=np.int64), -1)
        products = []
        for suffix, n in zip(suffixes, widths, strict=True):
            name = f"/model/layers.0/{suffix}/MatMul_quant"
            weight = rng.integers(-12, 13, (depth, n), np.int8)
            constants.append(numpy_helper.from_array(weight, suffix))
            args = [names[0], suffix, names[2], "weight_zero"]
            nodes.append(helper.make_node("MatMulInteger", args, [name + "_out"], name=name))
            products.append(name + "_out")
        depth = sum(widths)
        if len(products) > 1:
            combined = kind + "_cat"
            nodes.append(helper.make_node("Concat", products, [combined], name=combined, axis=2))
        else:
            combined, = products
        value = kind + "_float"
        nodes.append(helper.make_node("Cast", [combined], [value], name=value, to=TensorProto.FLOAT))
    tensors = [helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 3, 4]) for name in ("x", value)]
    stock = helper.make_model(helper.make_graph(nodes, "tiny", tensors[:1], tensors[1:], initializer=constants),
                              ir_version=10, opset_imports=[helper.make_opsetid("", 14)])
    ordered = rebuild(deepcopy(stock), tables)
    onnx.checker.check_model(ordered)
    users = defaultdict(list)
    for node in ordered.graph.node:
        if not node.name:
            node.name = node.output[0]
        for operand in node.input:
            users[operand].append(node)
    graph = SimpleNamespace(
        geometry=SimpleNamespace(layers=1), constants={x.name: x for x in ordered.graph.initializer},
        nodes={x.name: x for x in ordered.graph.node}, info={x.name: x for x in tensors},
        inputs={"x"}, outputs={value}, model=ordered, users=users,
    )
    return graph, stock, {"x": rng.normal(size=(1, 3, 4)).astype(np.float32)}


class ProjectionCuts(unittest.TestCase):
    def test_round_trip(self):
        graph, stock, feed = fixture()
        sites = extract(graph)
        self.assertEqual([s.widths for s in sites], [(4, 2, 2), (4,), (3, 3), (4,)])
        cuts = Partition(graph, projections=[site.call for site in sites])
        cuts.compile(graph)
        self.assertEqual(len(cuts.groups), 5)
        self.assertEqual(cuts.retained, 10)
        self.assertFalse(any(n.op_type in ("Gather", "MatMulInteger") for group in cuts.groups for n in group))
        taps = Graph.reference(graph, cuts.boundaries | {s.gathered for s in sites})(feed)
        for name, value in run(session(stock), feed).items():
            exact(name, taps[name], value)

        with tempfile.TemporaryDirectory() as tmp:
            both = find_spec("iree") and find_spec("iree.compiler") and find_spec("iree.runtime")
            suite = Suite(sites, "both" if both else "xla", Path(tmp))
            suite.build({(1, 3)}, taps, True)
            self.assertEqual(len(suite.plans), 4)
            self.assertEqual(len(suite.packed), 4)
            stock_matrices = original_weights(stock)
            self.assertEqual(len(stock_matrices), 7)
            compare_weights(sites, suite.packed, stock_matrices)
            stock_matrices[sites[0].call.outputs[0]]["sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "stock export"):
                compare_weights(sites, suite.packed, stock_matrices)
            self.assertEqual(len(suite.audits), 4)
            self.assertEqual(suite.pair_totals()["packed_centered"]["unsafe_pairs"], 0)
            self.assertIn("stale_qkv0", suite.pulses)
            self.assertTrue((Path(tmp) / "gate_up_1x3/packed.npz").exists())
            if both:
                self.assertTrue((Path(tmp) / "gate_up_1x3/iree_packed.flow.mlir").exists())
            for engine in suite.engines:
                for mode in ("source", "packed"):
                    def kernel(call, x, z, mode=mode, engine=engine):
                        params = suite.sites[call].weights if mode == "source" else suite.packed[call]
                        return suite.programs[engine, mode, (call.kind, x.shape[:2])](x, z, *params)
                    state = cuts.execute(feed, kernel)
                    for name in cuts.boundaries:
                        exact(name, state[name], taps[name])

    def test_extraction_rejects_wrong_assumptions(self):
        for fault in ("axis", "zero", "duplicate", "extra", "missing", "scalar", "dynamic"):
            with self.subTest(fault=fault):
                graph, _, _ = fixture()
                gather = next(n for n in graph.nodes.values() if n.op_type == "Gather")
                mm = next(n for n in graph.nodes.values() if n.op_type == "MatMulInteger")
                if fault == "axis":
                    gather.attribute[0].i = 1
                elif fault == "zero":
                    mm.input[2] = "other_zero"
                elif fault == "duplicate":
                    key = gather.input[1]
                    graph.constants[key] = numpy_helper.from_array(np.array([0, 1, 1, 3], np.int64), key)
                elif fault == "extra":
                    graph.users[gather.output[0]].append(mm)
                elif fault == "missing":
                    del graph.nodes[mm.name]
                elif fault == "scalar":
                    graph.constants["weight_zero"] = numpy_helper.from_array(np.array(1, np.int8), "weight_zero")
                else:
                    del graph.constants[mm.input[1]]
                with self.assertRaises(ValueError):
                    extract(graph)
                self.assertTrue(gather.output[0].startswith(PREFIX))

    def test_pinned_orders_and_digest(self):
        p = orders()
        self.assertEqual(set(p), {896, 4864})
        for d, n in ((896, 335), (4864, 19)):
            self.assertEqual(int(np.count_nonzero(p[d] != np.arange(d))), n)
            self.assertFalse(np.array_equal(p[d][p[d]], np.arange(d)))
        with self.assertRaisesRegex(ValueError, "digest"):
            load(None, Path(__file__))

    def test_real_parameter_free_snapshot(self):
        root = ROOT / "examples/gather/qwen"
        report = json.loads((root / "summary.json").read_text())
        self.assertEqual(report["ordered_sha256"], ORDERED_SHA256)
        plan = Plan.check((root / "source.mlir").read_bytes(), (root / "optimized.mlir").read_bytes())
        self.assertEqual(plan.spec.frame, (1, 26))
        self.assertEqual(plan.spec.widths, (4864, 4864))
        self.assertEqual(plan.spec.indices, tuple(orders()[896]))
        self.assertEqual(plan.proof, (root / "gate_up.lean").read_text())
        output_plan = {**plan.request, "widths": [896], "starts": [0]}
        witness = report["controls"]["stale_output3"]["witness"]
        self.assertEqual(certificate(output_plan, witness), (root / "stale_output3.lean").read_text())
        observations = report["gate_up_prefill"]
        for name in ("source", "packed"):
            hlo = (root / f"xla_{name}.hlo").read_text()
            for op, count in observations[f"xla_{name}"].items():
                self.assertEqual(hlo.count(f" {op}("), count)
            flow = (root / f"iree_{name}.flow.mlir").read_text()
            calls = [line.split("flow.dispatch ", 1)[1].split("(", 1)[0]
                     for line in flow.splitlines() if "flow.dispatch @" in line]
            self.assertEqual(calls, observations[f"iree_{name}"]["dispatches"])
        safe = [report["runs"][f"{engine}_{mode}"] for engine in ("xla", "iree") for mode in ("source", "packed")]
        self.assertTrue(all(entry["trace_equal"] for entry in safe))
        self.assertEqual(len({entry["projection_sha256"] for entry in safe}), 1)
        self.assertEqual(report["adjacent_pairs"]["packed_raw"]["unsafe_pairs"], 715)
        self.assertEqual(report["adjacent_pairs"]["packed_centered"]["unsafe_pairs"], 0)
        for engine in ("xla", "iree"):
            qkv, output = (report["runs"][f"{engine}_stale_{name}"] for name in ("qkv0", "output3"))
            self.assertFalse(qkv["trace_equal"])
            self.assertEqual(qkv["ids"], report["ordered_ids"])
            self.assertNotEqual(output["ids"][0], report["ordered_ids"][0])

    def test_clipped_pair(self):
        x, z = np.array([253, 253, 254, 253], np.uint8), np.array(253, np.uint8)
        w = np.array([-7, -127, 6, 0], np.int8)
        p = [0, 2, 1, 3]
        self.assertEqual(paired(x[p], z, w[p]), {"exact": 6, "saturated": 6, "clipped_pairs": []})
        self.assertEqual(paired(x, z, w), {"exact": 6, "saturated": 1140, "clipped_pairs": [0]})


if __name__ == "__main__":
    unittest.main()
