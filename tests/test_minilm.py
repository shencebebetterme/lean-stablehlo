"""Offline tests of the exact ONNX cut, XLA replacement and reference path."""

import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import jax
import numpy as np
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from fuse_qkv import checked_candidate
from minilm_graph import Partition, exact
import minilm_inputs as inputs
from replay_minilm import compile_graphs, intent_trial, pool, top_one
from replay_qkv import affine_qkv, checked_graphs, lower


def fixture(nonzero=False, split=False):
    """Two small blocks with an activation, projection branches and a residual."""
    nodes, initializers = [], []
    width = 4
    current = "x"
    rng = np.random.default_rng(77)
    for i in range(2):
        u, s, z = f"activation{i}", f"scale{i}", f"zero{i}"
        nodes.append(helper.make_node("DynamicQuantizeLinear", [current], [u, s, z], name=f"dql{i}"))
        if split:
            nodes.append(helper.make_node("DynamicQuantizeLinear", [current],
                                          [u + "b", s + "b", z + "b"], name=f"extra{i}"))
        outputs = []
        for p in ("query", "key", "value"):
            name = f"/encoder/layer.{i}/attention/self/{p}/MatMul_quant"
            # Small weights also avoid pairwise i16 saturation on older CPUs.
            w = rng.integers(-5, 6, (width, width), dtype=np.int8)
            zp = np.full(width, int(nonzero), dtype=np.int8)
            initializers.extend([numpy_helper.from_array(w, f"{name}_w"),
                                 numpy_helper.from_array(zp, f"{name}_zp")])
            a = u + "b" if split and p == "key" else u
            nodes.append(helper.make_node("MatMulInteger", [a, f"{name}_w", z, f"{name}_zp"],
                                          [name], name=name))
            outputs.append(name)
        sub, add, cast = f"sub{i}", f"add{i}", f"cast{i}"
        out = "residual" if i == 0 else "last_hidden_state"
        nodes.extend([helper.make_node("Sub", outputs[:2], [sub], name=sub),
                      helper.make_node("Add", [sub, outputs[2]], [add], name=add),
                      helper.make_node("Cast", [add], [cast], name=cast, to=TensorProto.FLOAT),
                      helper.make_node("Add", [cast, current], [out], name=out)])
        current = out
    src = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3, width])
    dst = helper.make_tensor_value_info(current, TensorProto.FLOAT, [2, 3, width])
    graph = helper.make_graph(nodes, "small", [src], [dst], initializer=initializers)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)], ir_version=9)


def sample(rows=3):
    return {"input_ids": np.arange(rows, dtype=np.int64)[:, None],
            "attention_mask": np.ones((rows, 1), np.int64),
            "token_type_ids": np.zeros((rows, 1), np.int64)}


class MiniLM(unittest.TestCase):
    def test_deployed_mlir_and_certificates(self):
        spec = jax.ShapeDtypeStruct
        x, z, w = spec((16, 64, 384), np.uint8), spec((), np.uint8), spec((384, 384), np.int8)
        before = lower(jax.jit(affine_qkv), x, z, w, w, w)
        graphs, gates, proofs = checked_graphs(before, "qkv")
        folder = ROOT / "examples/minilm"
        for name, graph in graphs.items():
            self.assertEqual((folder / (name + ".mlir")).read_text(), graph)
        for name, proof in proofs.items():
            self.assertEqual((folder / (name + ".lean")).read_text(), proof)
        report = json.loads((folder / "report.json").read_text())
        self.assertEqual(json.loads(json.dumps(gates)), report["modules"][0]["proof_gate"])
        for name, count in (("original", 3), ("fused", 1)):
            self.assertEqual((folder / (name + ".hlo")).read_text().count(" dot("), count)

    def test_partition_executes_all_stages(self):
        model = fixture()
        partition = Partition(model, layers=2, width=4)
        self.assertEqual(len(partition.segments), 3)
        self.assertEqual(sum(seg["nodes"] for seg in partition.manifest["segments"]) + 6,
                         len(model.graph.node))
        feed = {"x": np.linspace(-0.3, 0.4, 24, dtype=np.float32).reshape(2, 3, 4)}
        reference = partition.reference(feed)
        self.assertEqual(partition.check_integers(reference), 2 * 3 * 2 * 3 * 4)
        query = partition.sites[0].outputs[0]
        altered = {**reference, query: reference[query].copy()}
        altered[query].flat[0] += 1
        with self.assertRaisesRegex(ValueError, "NumPy int64 reference"):
            partition.check_integers(altered)
        for freeze in (False, True):
            sites = partition.sites if freeze else partition.sites[:1]
            compiled = [compile_graphs(s.args(reference), freeze) for s in sites]
            for variant in ("original", "fused", "swapped"):
                def project(layer, values, key=variant):
                    if freeze:
                        return compiled[layer][0][key](*values[:2])
                    return compiled[0][0][key](*values)

                good = reference if variant != "swapped" else None
                outputs = partition.execute(feed, project, good)
                same = np.array_equal(outputs["last_hidden_state"], reference["last_hidden_state"])
                self.assertEqual(same, variant != "swapped")
            if freeze:
                files0, files1 = [item[1] for item in compiled]
                with self.assertRaisesRegex(ValueError, "context"):
                    checked_candidate(files0["original.weights.mlir"], files1["fused.weights.mlir"], "qkv")
        with self.assertRaisesRegex(ValueError, "differs"):
            partition.execute(feed, lambda i, args: [np.zeros((2, 3, 4), np.int32)] * 3, reference)

    def test_unsupported_weights_and_activations(self):
        with self.assertRaisesRegex(ValueError, "zero-point"):
            Partition(fixture(nonzero=True), layers=2, width=4)
        with self.assertRaisesRegex(ValueError, "share"):
            Partition(fixture(split=True), layers=2, width=4)
        with self.assertRaisesRegex(ValueError, "missing projection"):
            Partition(fixture(), layers=3, width=4)

    def test_inputs_padding_and_cross_check(self):
        feed = sample()
        inputs.validate(feed)
        chunks = list(inputs.batches(feed, 2))
        self.assertEqual(chunks[1]["input_ids"].ravel().tolist(), [2, 2])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.npz"
            np.savez(path, **feed)
            checked = inputs.load(path)
            inputs.check_sample(path, checked)
            checked["input_ids"][0, 0] += 1
            with self.assertRaisesRegex(ValueError, "differs"):
                inputs.check_sample(path, checked)
        for key, value in (("input_ids", 30522), ("attention_mask", 0), ("token_type_ids", 2)):
            invalid = sample()
            invalid[key][0, 0] = value
            with self.assertRaises(ValueError):
                inputs.validate(invalid)
        with self.assertRaises(ValueError):
            inputs.validate({k: v.astype(np.int32) for k, v in feed.items()})
        with self.assertRaisesRegex(ValueError, "byte"):
            exact("signed zero", np.array(-0.0), np.array(+0.0))

    def test_pinned_download_and_cache(self):
        data = b"pinned"
        digest = hashlib.sha256(data).hexdigest()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(inputs.FILES, {"file": (6, digest)}):
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "missing"):
                inputs.fetch(root, "file", False)
            with patch.object(inputs, "urlopen", return_value=io.BytesIO(data + b"!")):
                with self.assertRaisesRegex(ValueError, "downloaded"):
                    inputs.fetch(root, "file", True)
            self.assertFalse((root / "file").exists())
            with patch.object(inputs, "urlopen", return_value=io.BytesIO(data)):
                self.assertEqual(inputs.fetch(root, "file", True), data)
            self.assertEqual(inputs.fetch(root, "file", False), data)
            (root / "file").write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "cached"):
                inputs.fetch(root, "file", True)
            self.assertEqual((root / "file").read_bytes(), b"broken")

    def test_search_and_training_index(self):
        hidden = np.array([[[1, 0], [0, 100]], [[0, 1], [100, 0]]], np.float32)
        vectors = pool(hidden, np.array([[1, 0], [1, 0]], np.int64))
        np.testing.assert_array_equal(vectors, np.eye(2))
        self.assertEqual(top_one(vectors, 0), [1, 0])
        self.assertEqual(top_one(np.concatenate((vectors, vectors)), 2), [0, 1])

        def encode(_, batch):
            x = batch["input_ids"][:, 0]
            return {"last_hidden_state": np.eye(2, dtype=np.float32)[x % 2, None]}

        with patch("replay_minilm.run", side_effect=encode):
            summary = intent_trial(None, sample(17), list("ab" * 8 + "a"),
                                   {"reference": vectors, "swapped": vectors[::-1]}, ["a", "b"])
        self.assertEqual(summary["predictions"]["reference"]["correct"], 2)
        self.assertEqual(summary["predictions"]["swapped"]["correct"], 0)


if __name__ == "__main__":
    unittest.main()
