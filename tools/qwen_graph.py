"""Cut the pinned Qwen2 ONNX graph at each cache or pair of GQA products.

The graph adapter, including the head layout and scheduling, is an empirical
boundary. Every exact-path cut value is compared with a tap on the original
model. The Lean certificates concern the separate StableHLO kernels.
"""

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from check_mlir import require
from minilm_graph import exact, run, session


@dataclass(frozen=True)
class Layer:
    fresh: tuple
    present: tuple
    expanded: tuple
    query: str
    transposed: str
    key: str
    scores: str
    probabilities: str
    product: str
    redirect: tuple

    def products(self):
        return self.query, self.key, self.scores, self.probabilities, self.product


@dataclass(frozen=True)
class Call:
    kind: str
    layer: int
    inputs: tuple
    outputs: tuple


def attributes(node):
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


class Graph:
    """Recognize one export family. Reject other representations of attention."""

    def __init__(self, model, geometry):
        self.geometry = geometry
        self.model = model
        require(model.ir_version == 10 and [(x.domain, x.version) for x in model.opset_import] == [("", 14)]
                and not model.functions, "unexpected ONNX version or local functions")
        g = model.graph
        self.nodes = {n.name: n for n in g.node}
        self.info = {x.name: x for x in [*g.value_info, *g.input, *g.output]}
        self.constants = {c.name: c for c in g.initializer}
        self.inputs = {x.name for x in g.input}
        self.outputs = {x.name for x in g.output}
        require(self.inputs == {"input_ids", "attention_mask", "position_ids",
                                *geometry.ports("past_key_values")}
                and self.outputs == {"logits", *geometry.ports("present")}, "unexpected Qwen ABI")
        require(not (self.inputs & self.constants.keys()) and not g.sparse_initializer
                and all(not onnx.external_data_helper.uses_external_data(c) for c in g.initializer),
                "expected embedded immutable constants")
        require(len(self.nodes) == len(g.node) and all(n.name and not n.domain for n in g.node),
                "expected unique standard ONNX nodes")
        self.users = defaultdict(list)
        for n in g.node:
            for x in n.input:
                self.users[x].append(n)
        self.f32("logits", None, None, geometry.vocab)
        self.layers = [self.layer(i) for i in range(geometry.layers)]

    def f32(self, name, *shape):
        require(name in self.info, f"missing value info for {name}")
        tensor = self.info[name].type.tensor_type
        dims = tensor.shape.dim
        require(tensor.elem_type == TensorProto.FLOAT and len(dims) == len(shape)
                and all(expected is None or expected == d.dim_value for expected, d in zip(shape, dims, strict=True)),
                f"unexpected shape or dtype for {name}")
        return name

    def layer(self, i):
        prefix = f"/model/layers.{i}/self_attn/"
        k, h, g, d = self.geometry.kv, self.geometry.heads, self.geometry.groups, self.geometry.width

        def node(name, op, count, **attrs):
            n = self.nodes.get(prefix + name)
            require(n is not None and n.op_type == op and len(n.input) == count and len(n.output) == 1
                    and attributes(n) == attrs, f"unexpected {prefix}{name} signature or attributes")
            return n

        def constant(name, value):
            require(name in self.constants and np.array_equal(numpy_helper.to_array(self.constants[name]), value),
                    f"unexpected index at {name}")

        fresh, present, expanded = [], [], []
        for j, port in enumerate(("key", "value")):
            past = f"past_key_values.{i}.{port}"
            append = node(f"Concat_{5 + j}", "Concat", 2, axis=-2)
            require(append.input[0] == past and append.output[0] == f"present.{i}.{port}",
                    "wrong cache operand or order")
            self.f32(past, None, k, None, d)
            fresh.append(self.f32(append.input[1], None, k, None, d))
            present.append(self.f32(append.output[0], None, k, None, d))
            lift = node(("Unsqueeze_12", "Unsqueeze_21")[j], "Unsqueeze", 2)
            constant(lift.input[1], [2])
            repeat = node(("Expand", "Expand_1")[j], "Expand", 2)
            flat = node(("Reshape_4", "Reshape_6")[j], "Reshape", 2, allowzero=0)
            require(lift.input[0] == present[j] and repeat.input[0] == lift.output[0]
                    and flat.input[0] == repeat.output[0], "unexpected head replication chain")
            self.f32(lift.output[0], None, k, 1, None, d)
            self.f32(repeat.output[0], None, k, g, None, d)
            expanded.append(self.f32(flat.output[0], None, h, None, d))

        transpose = node("Transpose_3", "Transpose", 1, perm=[0, 1, 3, 2])
        query, key = (node(f"Mul_{j}", "Mul", 2) for j in (8, 9))
        require(transpose.input[0] == expanded[0] and key.input[0] == transpose.output[0],
                "expected a scaled transposed key")
        for scale in (query.input[1], key.input[1]):
            require(scale in self.constants and self.constants[scale].data_type == TensorProto.FLOAT
                    and list(self.constants[scale].dims) == [1], "expected scalar attention scales")
        qk, pv = node("MatMul", "MatMul", 2), node("MatMul_1", "MatMul", 2)
        mask, softmax = node("Add_3", "Add", 2), node("Softmax", "Softmax", 1, axis=-1)
        require(list(qk.input) == [query.output[0], key.output[0]] and mask.input[0] == qk.output[0]
                and softmax.input[0] == mask.output[0] and list(pv.input) == [softmax.output[0], expanded[1]],
                "unexpected attention wiring")
        # In compact mode the mask must depend only on the time dimension.
        # Check the only other use of repeated K before redirecting Shape.
        readers = [n for n in self.users[expanded[0]] if n.name != transpose.name]
        require(len(readers) == 1 and readers[0].op_type == "Shape" and not readers[0].attribute
                and self.users[expanded[1]] == [pv], "unexpected additional head consumers")
        gather = self.users[readers[0].output[0]]
        require(len(gather) == 1 and gather[0].op_type == "Gather" and attributes(gather[0]) == {"axis": 0},
                "mask must gather a scalar from the KV shape")
        constant(gather[0].input[1], 2)
        return Layer(
            tuple(fresh), tuple(present), tuple(expanded),
            self.f32(query.output[0], None, h, None, d),
            self.f32(transpose.output[0], None, h, d, None),
            self.f32(key.output[0], None, h, d, None),
            self.f32(qk.output[0], None, h, None, None),
            self.f32(softmax.output[0], None, h, None, None),
            self.f32(pv.output[0], None, h, None, d),
            (readers[0].name, transpose.name),
        )

    def reference(self, boundaries):
        """Expose internal tensors only in a second copy of the executor."""
        plain = session(self.model)
        tapped = self.model.graph.output
        n = len(tapped)
        try:
            tapped.extend(self.info[x] for x in sorted(boundaries - self.outputs))
            instrumented = session(self.model)
        finally:
            del tapped[n:]

        def evaluate(feed):
            official = run(plain, feed)
            values = run(instrumented, feed)
            for name, array in official.items():
                exact("tapped graph " + name, values[name], array)
            return values

        return evaluate


class Partition:
    """Run retained nodes in ORT. Only explicit Call outputs cross back from an external kernel."""

    def __init__(self, graph, products=False, *, attention=False, projections=None):
        require(sum((bool(products), bool(attention), projections is not None)) <= 1,
                "choose one partition boundary")
        nodes = dict(graph.nodes)
        info = dict(graph.info)
        if projections is not None:
            self._assign(graph, nodes, info, list(projections), {})
            return
        calls, early = [], {}
        for i, layer in enumerate(graph.layers):
            # Keep Q, K and V together at the first cut. This keeps shared
            # quantizers local to one segment, even for the delayed V operand.
            if attention:
                # The JAX function takes compact pre-scaled keys. Move the
                # scalar multiplication onto the raw key before replication
                # and leave transpose, both products, bias and softmax to JAX.
                prefix = f"/model/layers.{i}/self_attn/"
                scale = prefix + "Mul_9"
                bias = nodes[prefix + "Add_3"].input[1]
                calls.append(Call("attention", i, (layer.query, layer.key, layer.present[1], bias),
                                  (layer.product,)))
                for name in (layer.redirect[0], scale):
                    nodes[name] = deepcopy(nodes[name])
                    nodes[name].input[0] = layer.present[0]
                info[layer.key] = deepcopy(info[layer.present[0]])
                info[layer.key].name = layer.key
            elif products:
                early[layer.present[1]] = len(calls)
                calls.append(Call("qk", i, (layer.query, layer.key), (layer.scores,)))
                calls.append(Call("pv", i, (layer.probabilities, layer.present[1]), (layer.product,)))
                # Retain the two original ONNX Concat nodes. Bypass both
                # expansions and apply the unchanged transpose/scale to K.
                for name in layer.redirect:
                    nodes[name] = deepcopy(nodes[name])
                    nodes[name].input[0] = layer.present[0]
                for name in (layer.transposed, layer.key):
                    info[name] = deepcopy(info[name])
                    info[name].type.tensor_type.shape.dim[1].dim_value = graph.geometry.kv
            else:
                early[layer.query] = len(calls)
                calls.append(Call("cache", i, layer.fresh, layer.present + layer.expanded))
        self._assign(graph, nodes, info, calls, early)

    def _assign(self, graph, nodes, info, calls, early):
        self.calls = calls
        replaced = {x for call in calls for x in call.outputs}
        # Reverse liveness assigns each retained node to the earliest cut
        # needing any of its outputs. Unused expansion shape logic disappears.
        need = dict.fromkeys(graph.outputs, len(calls))
        need.update(early)
        groups = [[] for _ in range(len(calls) + 1)]
        for i, call in enumerate(calls):
            for x in call.inputs:
                need[x] = min(i, need.get(x, len(calls)))
        for node in reversed(nodes.values()):
            if set(node.output) & replaced:
                require(set(node.output) <= replaced, "partial node replacement")
                continue
            stage = min((need[x] for x in node.output if x in need), default=-1)
            if stage >= 0:
                groups[stage].append(node)
                for x in node.input:
                    if x:
                        need[x] = min(need.get(x, len(calls)), stage)
        self.retained = sum(map(len, groups))
        live = graph.outputs | {x for call in calls for x in call.inputs}
        cuts = []
        for group in groups:
            group.reverse()
            made = {x for n in group for x in n.output}
            required = {x for n in group for x in n.input if x and x not in made}
            ins = required - graph.constants.keys()
            live.update(ins)
            cuts.append((made, ins, sorted(required & graph.constants.keys())))
        require(live <= info.keys(), f"missing boundary metadata for {sorted(live - info.keys())}")
        self.boundaries = replaced | (live - graph.inputs)
        self.groups = groups
        self.cuts = cuts
        self.live = live
        self.info = info
        self.segments = []

    def compile(self, graph):
        """Only keep the current collection of ORT sessions resident."""
        require(not self.segments, "segments already compiled")
        info, live, calls = self.info, self.live, self.calls
        available = set(graph.inputs)
        for i, (group, (made, ins, initializers)) in enumerate(zip(self.groups, self.cuts, strict=True)):
            require(ins <= available, f"unavailable inputs to segment {i}")
            outputs = made & live
            segment = helper.make_model(helper.make_graph(
                group, f"segment_{i}", [info[x] for x in sorted(ins)], [info[x] for x in sorted(outputs)],
                initializer=[graph.constants[x] for x in initializers]),
                ir_version=graph.model.ir_version, opset_imports=graph.model.opset_import)
            onnx.checker.check_model(segment)
            self.segments.append(session(segment))
            available.update(outputs)
            if i < len(calls):
                require(set(calls[i].inputs) <= available, f"missing inputs to cut {i}")
                available.update(calls[i].outputs)
        require(graph.outputs <= available, "lost required ONNX outputs")

    def execute(self, feed, kernel):
        require(len(self.segments) == len(self.calls) + 1, "compile the partition first")
        state = dict(feed)
        for i, segment in enumerate(self.segments):
            state.update(run(segment, state))
            if i < len(self.calls):
                call = self.calls[i]
                values = kernel(call, *(state[x] for x in call.inputs))
                state.update(zip(call.outputs, values, strict=True))
        return state

    def summary(self):
        return {"onnx_segments": len(self.groups), "retained_nodes": self.retained,
                "xla_sites": len(self.calls), "boundaries": len(self.boundaries)}
