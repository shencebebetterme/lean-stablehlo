"""Local ONNX dynamic quantizer, intervention and cross-project evidence checks."""

import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from onnx import helper, numpy_helper, TensorProto

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from minilm_graph import run, session
from pair_intervention import INDEX, scatter
from qwen_census import compare, excerpt, incidents, quantizer, split
from qwen_graph import Call
from qwen_ordered import Site


class QwenCensus(unittest.TestCase):
    def test_dynamic_probe_endpoints(self):
        for k, rows in ((2, 3), (508, 3), (510, 4), (896, 4), (4864, 12)):
            result = quantizer(k)
            self.assertEqual((result["rows"], result["scale"], result["zero"]), (rows, 1, 255))

    def test_scatter_changes_exactly_one_integer_and_preserves_graph(self):
        t = TensorProto
        location = INDEX
        shape = [1, 2, 512]
        w = np.tile(np.array([[4], [-6]], np.int8), (1, shape[-1]))
        graph = helper.make_graph(
            [helper.make_node("MatMulInteger", ["x", "w"], ["y"]),
             helper.make_node("Identity", ["y"], ["out"])],
            "clip", [helper.make_tensor_value_info("x", t.UINT8, [1, 2, 2])],
            [helper.make_tensor_value_info("out", t.INT32, shape)], initializer=[numpy_helper.from_array(w, "w")])
        model = helper.make_model(graph, ir_version=10, opset_imports=[helper.make_opsetid("", 14)])
        feed = {"x": np.array([[[128, 130], [5, 6]]], np.uint8)}
        original = model.SerializeToString()
        base = run(session(model), feed)["out"]
        executor = scatter(SimpleNamespace(model=model), "y", shape)
        self.assertEqual(original, model.SerializeToString())
        for v in (base[location], -13668):
            result = run(executor, {**feed, "new_i32": np.array([v], np.int32)})
            expected = base.copy()
            expected[location] = v
            np.testing.assert_array_equal(result["before_scalar"], base)
            np.testing.assert_array_equal(result["out"], expected)

    def test_channel_mapping_and_negative_comparisons(self):
        call = Call("qkv", 0, ("x", "z"), ("a", "c"))
        site = Site(call, "g", (1, 0), (np.zeros((2, 2), np.int8), np.array([[64, 65]], np.int8)))
        order = {"a": 88, "c": 84}
        hits = list(incidents(order, site, [(2, 0, 64, 65, -128)]))
        self.assertEqual(hits, [[84, 0, 0, 64, 65, -128]])
        y = np.array([[[0, 0, -32895], [0, 0, -128], [0, 0, -128]]], np.int32)
        encoded = excerpt(split(order, site, y), split(order, site, np.array([[0, 0, 1]], np.int32)))
        self.assertEqual(encoded, struct.pack("<IIBHiii", 84, 0, 3, 1, -32895, -128, -128))
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            streams = {"packed": b"abcd", "wide": b"efgh"}
            (p / "paired.i32").write_bytes(streams["packed"])
            (p / "wide.i32").write_bytes(streams["wide"])
            (p / "incidents.json").write_text(json.dumps(hits))
            (p / "observed.bin").write_bytes(encoded)
            self.assertTrue(compare(p, streams, encoded, hits))
            with self.assertRaisesRegex(ValueError, "columns"):
                compare(p, streams, encoded[:-1], hits)
            with self.assertRaisesRegex(ValueError, "positions"):
                compare(p, streams, encoded, [])
            (p / "host.i32").write_bytes(streams["packed"])
            self.assertEqual(compare(p, streams, encoded, hits)["host"], "packed")
            (p / "haswell.i32").write_bytes(b"unknown")
            with self.assertRaisesRegex(ValueError, "haswell"):
                compare(p, streams, encoded, hits)


if __name__ == "__main__":
    unittest.main()
