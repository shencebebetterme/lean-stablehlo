"""Offline integration on two tiny attention layers. No weights or network."""

from copy import deepcopy
import hashlib
import itertools
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from minilm_graph import exact, run, session
from qwen_graph import Graph, Partition
import qwen_inputs as q
from qwen_intervention import adjacent
from qwen_kernels import Cache, Kernels
from gqa_score import rounded, sample
from qwen_rounding import instrument, scale_only
from replay_qwen import Experiment
from replay_qwen_attention import Attention


GEOMETRY = q.Geometry(layers=2, kv=2, groups=3, width=4, vocab=24)


def fixture():
    """Dynamic-length, quantized two-block graph with the Qwen cut signatures."""
    g = GEOMETRY
    k, h, d = g.kv, g.heads, g.width
    rng = np.random.default_rng(12095)
    nodes, constants, info = [], [], []
    spec = helper.make_tensor_value_info

    def constant(name, data):
        constants.append(numpy_helper.from_array(np.asarray(data), name))
        return name

    def weight(name, shape):
        return constant(name, rng.uniform(-0.5, 0.5, shape).astype(np.float32))

    def op(name, kind, args, shape, *, output=None, dtype=T.FLOAT, **attrs):
        name = prefix + name
        result = output or name + "_output_0"
        nodes.append(helper.make_node(kind, args, [result], name=name, **attrs))
        if output is None:
            info.append(spec(result, dtype, shape))
        return result

    inputs = [spec(n, T.INT64, [1, "t" if n == "attention_mask" else "s"])
              for n in ("input_ids", "attention_mask", "position_ids")]
    inputs.extend(spec(x, T.FLOAT, [1, k, "past", d]) for x in g.ports("past_key_values"))
    outputs = [spec("logits", T.FLOAT, [1, "s", g.vocab])]
    outputs.extend(spec(x, T.FLOAT, [1, k, "t", d]) for x in g.ports("present"))
    prefix = ""
    x = op("embed", "Gather", [weight("table", (g.vocab, k*d)), "input_ids"], [1, "s", k*d], axis=0)
    for name, data in {"scale": np.array([0.5], np.float32), "key_shape": [0, 0, k, d],
                       "query_shape": [0, 0, h, d], "insert": [2], "repeat": [1, k, g.groups, 1, d],
                       "flatten": [1, h, -1, d], "merge": [1, -1, h*d], "axis": np.int64(2),
                       "mask_axes": [1, 2], "query_axes": [1, 3]}.items():
        constant(name, data)
    for i in range(g.layers):
        prefix = f"/model/layers.{i}/self_attn/"
        raw = op("raw", "Reshape", [x, "key_shape"], [1, "s", k, d])
        key = op("key", "Transpose", [raw], [1, k, "s", d], perm=[0, 2, 1, 3])
        value = op("value", "Mul", [key, "scale"], [1, k, "s", d])
        q0 = op("project", "MatMul", [x, weight(prefix + "q", (k*d, h*d))], [1, "s", h*d])
        q1 = op("query", "Reshape", [q0, "query_shape"], [1, "s", h, d])
        q2 = op("transpose", "Transpose", [q1], [1, h, "s", d], perm=[0, 2, 1, 3])
        query = op("Mul_8", "Mul", [q2, "scale"], [1, h, "s", d])
        expanded = []
        for p, port in enumerate(("key", "value")):
            bank = op(f"Concat_{5+p}", "Concat", [f"past_key_values.{i}.{port}", (key, value)[p]],
                      None, output=f"present.{i}.{port}", axis=-2)
            extra = op(("Unsqueeze_12", "Unsqueeze_21")[p], "Unsqueeze", [bank, "insert"], [1, k, 1, "t", d])
            repeat = op(("Expand", "Expand_1")[p], "Expand", [extra, "repeat"], [1, k, g.groups, "t", d])
            expanded.append(op(("Reshape_4", "Reshape_6")[p], "Reshape", [repeat, "flatten"],
                               [1, h, "t", d], allowzero=0))
        time = op("Shape", "Shape", [expanded[0]], [4], dtype=T.INT64)
        length = op("Gather", "Gather", [time, "axis"], [], dtype=T.INT64, axis=0)
        shift = op("Cast", "Cast", [length], [], to=T.FLOAT)
        cols = op("mask", "Unsqueeze", ["attention_mask", "mask_axes"], [1, 1, 1, "t"], dtype=T.INT64)
        rows = op("positions", "Unsqueeze", ["position_ids", "query_axes"], [1, 1, "s", 1], dtype=T.INT64)
        indices = op("indices", "Add", [rows, cols], [1, 1, "s", "t"], dtype=T.INT64)
        base = op("floats", "Cast", [indices], [1, 1, "s", "t"], to=T.FLOAT)
        bias = op("bias", "Add", [base, shift], [1, 1, "s", "t"])
        transpose = op("Transpose_3", "Transpose", [expanded[0]], [1, h, d, "t"], perm=[0, 1, 3, 2])
        scaled = op("Mul_9", "Mul", [transpose, "scale"], [1, h, d, "t"])
        scores = op("MatMul", "MatMul", [query, scaled], [1, h, "s", "t"])
        masked = op("Add_3", "Add", [scores, bias], [1, h, "s", "t"])
        prob = op("Softmax", "Softmax", [masked], [1, h, "s", "t"], axis=-1)
        prod = op("MatMul_1", "MatMul", [prob, expanded[1]], [1, h, "s", d])
        joined = op("Transpose_4", "Transpose", [prod], [1, "s", h, d], perm=[0, 2, 1, 3])
        merged = op("Reshape_7", "Reshape", [joined, "merge"], [1, "s", h*d])
        quant = [prefix + port for port in ("codes", "out_scale", "zero")]
        nodes.append(helper.make_node("DynamicQuantizeLinear", [merged], quant,
                                      name=prefix + "Reshape_7_output_0_QuantizeLinear"))
        out = op("dequant", "DequantizeLinear", quant, [1, "s", h*d])
        if i + 1 < g.layers:
            x = op("output", "MatMul", [out, weight(prefix + "o", (h*d, k*d))], [1, "s", k*d])
        else:
            op("output", "Identity", [out], None, output="logits")
    model = helper.make_model(helper.make_graph(nodes, "fixture", inputs, outputs, constants, value_info=info),
                              opset_imports=[helper.make_opsetid("", 14)], ir_version=10)
    onnx.checker.check_model(model)
    return model


class Qwen(unittest.TestCase):
    def test_end_to_end(self):
        graph = Graph(fixture(), GEOMETRY)
        kernels = Kernels(GEOMETRY)
        pipeline = Experiment(graph, 5, kernels, True)
        with self.assertRaisesRegex(ValueError, "capacity"):
            pipeline.run({"primary": ([1, 4, 2], 4)})
        case = pipeline.run({"primary": ([1, 4, 2], 3)})["primary"]
        self.assertEqual([s["live_length"] for s in case["ort"]], [3, 4, 5])
        for plan in ("original", "incremental"):
            self.assertEqual(case["cache"]["traces"][plan], case["ort"])
        self.assertNotEqual(case["cache"]["traces"]["tiled"][0]["logits_sha256"],
                            case["ort"][0]["logits_sha256"])
        self.assertEqual(case["cache"]["exact_boundary_checks"], 6 * len(pipeline.cache.boundaries))
        self.assertEqual(len(pipeline.cache.calls), 2)
        self.assertEqual(len(pipeline.products.calls), 4)
        # At live length 4 the head width equals the time dimension,
        # so QK and PV share the same checked specialization.
        self.assertEqual(len(kernels.compiled), 7)
        self.assertIn('product_1_2_3_1_4_4', kernels.compiled)
        for k in case["products"]["isolated"]:
            self.assertEqual(len(k["sites"]), 4)
        for steps in case["products"]["traces"].values():
            self.assertEqual(len(steps), 3)

    def test_portable_attention_in_the_loop(self):
        graph = Graph(fixture(), GEOMETRY)
        app = Attention(graph, "xla")
        case = app.run({"test": ([1, 4, 2], 2)})["test"]
        self.assertEqual(set(app.specializations), {"attention_3_3", "attention_1_4"})
        self.assertEqual(len(case["isolated"]), 2)
        self.assertEqual(len(case["isolated"][0]), GEOMETRY.layers)
        self.assertGreater(case["isolated"][0][0]["xla"]["tiled"]["changed"], 0)
        for steps in case["traces"]["xla"].values():
            self.assertEqual([s["live_length"] for s in steps], [3, 4])
        with self.assertRaisesRegex(ValueError, "boundary"):
            Partition(graph, products=True, attention=True)

    def test_two_independent_interventions(self):
        graph = Graph(fixture(), GEOMETRY)
        snapshot = graph.model.SerializeToString()
        layer = graph.layers[0]
        feed = q.inputs(GEOMETRY, [1, 4, 2], GEOMETRY.empty(), 0)
        official = run(session(graph.model), feed)
        index = (0, 2, 2, 1)
        controlled, (_, scale, _) = instrument(graph, 0, index, [1, 6, 3, 3])
        ref = graph.reference({layer.scores})(feed)
        scores = ref[layer.scores]
        state = run(controlled, {**feed, "new_scalar": np.array([scores[index]], np.float32)})
        for name in graph.outputs:
            exact(name, state[name], official[name])
        altered = run(controlled, {**feed, "new_scalar": np.array([10], np.float32)})
        self.assertEqual(np.count_nonzero(altered[layer.scores] != scores), 1)
        with_scale = scale_only(graph, scale)
        restored = run(with_scale, {**feed, scale: state[scale]})
        for name in graph.outputs:
            exact(name, restored[name], official[name])
        self.assertEqual(graph.model.SerializeToString(), snapshot)

    def test_stale_prefix_and_overflow(self):
        g = GEOMETRY
        model = Graph(fixture(), g)
        partition = Partition(model)
        partition.compile(model)
        cache = Cache(Kernels(g), 2, "incremental")
        feed = q.inputs(g, [3], g.empty(), 0)
        state = cache.execute(partition, feed)
        past = {x: state[y] for x, y in zip(g.ports("past_key_values"), g.ports("present"), strict=True)}
        with self.assertRaisesRegex(ValueError, "live length"):
            q.inputs(g, [1], past, 0)
        with self.assertRaisesRegex(ValueError, "overflow"):
            cache.execute(partition, q.inputs(g, [1, 2], past, 1))
        raw, view = cache.state[0]
        cache.state[0] = (raw, np.full_like(view, 55))
        with self.assertRaisesRegex(ValueError, "expanded prefix"):
            cache.execute(partition, q.inputs(g, [1], past, 1))
        self.assertEqual(cache.live, 1)

    def test_unsupported_graph(self):
        model = fixture()
        for name, mutation in [
            ("Concat_5", lambda n: n.input.reverse()),
            ("Transpose_3", lambda n: n.attribute[0].ints.reverse()),
            ("Unsqueeze_12", lambda n: n.input.__setitem__(1, "axis")),
            ("Mul_9", lambda n: n.input.__setitem__(1, "repeat")),
            ("MatMul_1", lambda n: n.input.reverse()),
            ("Softmax", lambda n: setattr(n.attribute[0], "i", 2)),
            ("Shape", lambda n: n.input.__setitem__(0, "present.0.value")),
            ("Gather", lambda n: n.input.__setitem__(1, "insert")),
        ]:
            altered = deepcopy(model)
            node = next(n for n in altered.graph.node if n.name == "/model/layers.0/self_attn/" + name)
            mutation(node)
            with self.subTest(node=name), self.assertRaises(ValueError):
                Graph(altered, GEOMETRY)

    def test_nonmonotone_search(self):
        for labels in itertools.product((0, 1, 2), repeat=6):
            if labels[0] == labels[-1]:
                continue
            j = adjacent(len(labels)-1, labels.__getitem__, labels[0], labels[-1])
            self.assertEqual(labels[j], labels[0])
            self.assertNotEqual(labels[j], labels[j+1])

    def test_exact_dot_replay_and_midpoint(self):
        _, _, word, total = sample()
        self.assertEqual(word, 0x42298a63)
        self.assertEqual(total, "381771419335326403/9007199254740992")
        tie = np.array([1, 2**-12], np.float32)
        with self.assertRaisesRegex(ValueError, "replay failed"):
            rounded(tie, tie)

    def test_digest_validation(self):
        content = b"fixed"
        name = "fixture"
        with tempfile.TemporaryDirectory() as tmp, patch.dict(q.FILES, {
            name: (len(content), hashlib.sha256(content).hexdigest())}):
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "missing"):
                q.fetch(root, name, False)
            (root / name).write_bytes(content)
            self.assertEqual(q.fetch(root, name, False), root / name)
            (root / name).write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                q.fetch(root, name, True)
            self.assertEqual((root / name).read_bytes(), b"other")


if __name__ == "__main__":
    unittest.main()
