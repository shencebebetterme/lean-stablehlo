"""Partition a pinned MiniLM graph at six triples of MatMulInteger nodes.

All remaining nodes execute in their original relative order in ONNX Runtime.
The seven segments expose just the tensors needed across an execution boundary.
"""

from dataclasses import dataclass
import hashlib

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

from check_mlir import require
from qkv_mlir import PORTS


def session(model):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])


def run(executor, state):
    inputs = {v.name: state[v.name] for v in executor.get_inputs()}
    names = [v.name for v in executor.get_outputs()]
    return dict(zip(names, executor.run(names, inputs), strict=True))


def exact(label, actual, expected):
    require(actual.shape == expected.shape and actual.dtype == expected.dtype,
            f"{label} shape or element type changed")
    a, b = (v.reshape(-1).view(np.uint8) for v in (actual, expected))
    if not np.array_equal(a, b):
        index = int(np.argmax(a != b))
        raise ValueError(f"{label} differs at byte {index}, got {a[index]}, expected {b[index]}")


@dataclass
class Site:
    nodes: tuple
    weights: tuple
    zero_points: tuple

    @property
    def activation(self):
        return self.nodes[0].input[0]

    @property
    def zero(self):
        return self.nodes[0].input[2]

    @property
    def outputs(self):
        return tuple(n.output[0] for n in self.nodes)

    def args(self, state):
        return state[self.activation], state[self.zero], *self.weights

    def sample(self, state):
        return {"node": np.array(self.nodes[0].name), "a": state[self.activation],
                "b": self.weights[0].T, "a_zero": state[self.zero], "b_zero": self.zero_points[0],
                "expected": state[self.outputs[0]]}


def named_sites(model, info, layers, width):
    """Check the exact ONNX fragment to which the affine theorem applies."""
    nodes = {n.name: n for n in model.graph.node}
    producers = {out: n for n in model.graph.node for out in n.output}
    constants = {v.name: v for v in model.graph.initializer}
    require(len(nodes) == len(model.graph.node), "expected unique node names")

    def typed(name, dtype, rank):
        typ = info[name].type.tensor_type
        require(typ.elem_type == dtype and typ.HasField("shape") and len(typ.shape.dim) == rank,
                f"unexpected type or rank for {name}")
        if rank:
            require(typ.shape.dim[-1].dim_value == width, f"unexpected channel count for {name}")

    sites = []
    for i in range(layers):
        names = tuple(f"/encoder/layer.{i}/attention/self/{p}/MatMul_quant" for p in PORTS)
        require(all(name in nodes for name in names), f"missing projection in layer {i}")
        triple = tuple(nodes[name] for name in names)
        weights, zero_points = [], []
        for node in triple:
            require(node.op_type == "MatMulInteger" and not node.domain and not node.attribute
                    and len(node.input) == 4 and len(node.output) == 1,
                    f"unsupported projection at {node.name}")
            u, b, z, bz = node.input
            require((u, z) == (triple[0].input[0], triple[0].input[2]),
                    "Q, K, V must share the activation and its zero point")
            dql = producers.get(u)
            require(dql is not None and dql.op_type == "DynamicQuantizeLinear" and not dql.domain
                    and not dql.attribute and len(dql.output) == 3 and dql.output[0] == u
                    and dql.output[2] == z, "expected a shared DynamicQuantizeLinear")
            typed(u, TensorProto.UINT8, 3)
            typed(z, TensorProto.UINT8, 0)
            typed(node.output[0], TensorProto.INT32, 3)
            require(b in constants and bz in constants, "weights and zero points must be constants")
            w, zp = (numpy_helper.to_array(constants[name]) for name in (b, bz))
            require(w.dtype == np.int8 and w.shape == (width, width),
                    f"expected i8 input-by-output weight at {node.name}")
            require(zp.dtype == np.int8 and zp.shape == (width,) and not np.any(zp),
                    f"expected a zero i8 weight zero-point vector at {node.name}")
            weights.append(np.ascontiguousarray(w.T))
            zero_points.append(zp)
        sites.append(Site(triple, tuple(weights), tuple(zero_points)))
    return sites


def split(model, sites):
    """Place each ordinary op in the latest segment before its first consumer.

    Stage i executes before projection triple i. Its three integer results
    become available to stage i+1. A backward traversal keeps each Constant
    with its earliest use. The original graph is topologically ordered.
    """
    targets = {n.name: i for i, site in enumerate(sites) for n in site.nodes}
    last = len(sites)
    segments = [[] for _ in range(last + 1)]
    needed = {}
    for node in reversed(model.graph.node):
        stage = min(needed.get(name, last) for name in node.output)
        if node.name in targets:
            require(stage == targets[node.name] + 1, f"unanticipated consumer of {node.name}")
            stage -= 1
        else:
            segments[stage].append(node)
        for name in node.input:
            if name:
                needed[name] = min(needed.get(name, last), stage)
    for segment in segments:
        segment.reverse()
    require(sum(map(len, segments)) + 3 * last == len(model.graph.node),
            "the partition must account for every node")
    return segments


class Partition:
    """Execute the unmodified graph, a tapped reference and the partition."""

    def __init__(self, model, layers=6, width=384):
        onnx.checker.check_model(model)
        require(not model.functions and not model.graph.sparse_initializer and
                all(not n.domain and all(a.type not in (onnx.AttributeProto.GRAPH,
                                                       onnx.AttributeProto.GRAPHS)
                                         for a in n.attribute) for n in model.graph.node),
                "expected a flat standard-domain graph")
        inferred = onnx.shape_inference.infer_shapes(model).graph
        info = {v.name: v for v in [*inferred.input, *inferred.output, *inferred.value_info]}
        self.sites = named_sites(model, info, layers, width)
        groups = split(model, self.sites)
        constants = {v.name: v for v in model.graph.initializer}
        inputs = {v.name for v in model.graph.input}
        require(not inputs.intersection(constants), "overridable initializers are unsupported")
        outputs = [v.name for v in model.graph.output]
        require(outputs == ["last_hidden_state"], "expected a single final hidden state")
        live = set(outputs)
        for group in [*groups, *(s.nodes for s in self.sites)]:
            produced = {x for n in group for x in n.output}
            live.update(x for n in group for x in n.input if x and x not in produced and x not in constants)
        require(live <= set(info), "missing inferred type for a boundary tensor")
        self.original = session(model)
        tapped = onnx.ModelProto()
        tapped.CopyFrom(model)
        tapped.graph.output.extend(info[x] for x in sorted(live - inputs - set(outputs)))
        onnx.checker.check_model(tapped)
        self.tapped = session(tapped)
        self.segments = []
        self.manifest = {"nodes": len(model.graph.node), "segments": [], "projections": [
            [n.name for n in s.nodes] for s in self.sites
        ]}
        available = set(inputs)
        for i, nodes in enumerate(groups):
            produced = {x for n in nodes for x in n.output}
            needed = {x for n in nodes for x in n.input if x and x not in produced}
            ins, outs = sorted(needed - set(constants)), sorted(produced & live)
            require(set(ins) <= available, f"stage {i} requires unavailable inputs")
            graph = helper.make_graph(nodes, f"segment_{i}", [info[x] for x in ins],
                                      [info[x] for x in outs],
                                      initializer=[constants[x] for x in sorted(needed & set(constants))])
            segment = helper.make_model(graph, opset_imports=model.opset_import, ir_version=model.ir_version)
            onnx.checker.check_model(segment)
            self.segments.append(session(segment))
            self.manifest["segments"].append({
                "nodes": len(nodes), "inputs": ins, "outputs": outs,
                "sha256": hashlib.sha256(segment.SerializeToString()).hexdigest(),
            })
            available.update(outs)
            if i < len(self.sites):
                site = self.sites[i]
                require({site.activation, site.zero} <= available,
                        f"stage {i} did not expose its activation and zero point")
                available.update(site.outputs)
        require(live <= available, "incomplete live tensor coverage")

    def reference(self, feed):
        hidden = run(self.original, feed)["last_hidden_state"]
        values = run(self.tapped, feed)
        exact("instrumented hidden state", values["last_hidden_state"], hidden)
        return values

    def check_integers(self, reference):
        """Check all first-batch dot results without relying on either byte-dot backend."""
        count = 0
        for site in self.sites:
            u, zero, *weights = site.args(reference)
            centered = u.astype(np.int64) - int(zero)
            for name, w in zip(site.outputs, weights, strict=True):
                expected = centered @ w.astype(np.int64).T
                exact(f"NumPy int64 reference for {name}", reference[name].astype(np.int64), expected)
                count += expected.size
        return count

    def execute(self, feed, project, reference=None):
        """Feed actual XLA outputs back into the following ORT segment."""
        state = dict(feed)
        for i, segment in enumerate(self.segments):
            values = run(segment, state)
            if reference is not None:
                for name, value in values.items():
                    exact(name, value, reference[name])
            state.update(values)
            if i < len(self.sites):
                site = self.sites[i]
                projected = project(i, site.args(state))
                for name, value in zip(site.outputs, projected, strict=True):
                    if reference is not None:
                        exact(name, value, reference[name])
                    state[name] = value
        return state
