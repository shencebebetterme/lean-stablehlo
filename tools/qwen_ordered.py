"""Recover and inspect one digest-pinned ONNX graph with explicit activation orders."""

from collections import Counter
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from check_mlir import ROOT, require
from qwen_graph import Call, Graph, Partition, attributes


ORDERED_SHA256 = "f61d60c24759a3e10e814e873fc44601f9364bf41fc06cec486ac2285a127ef6"
PREFIX = "__lean_pair_"
FAMILIES = {
    "qkv": ("self_attn/q_proj", "self_attn/k_proj", "self_attn/v_proj"),
    "output": ("self_attn/o_proj",),
    "gate_up": ("mlp/gate_proj", "mlp/up_proj"),
    "down": ("mlp/down_proj",),
}


def original_weights(model):
    """Record the stock ONNX matrices by output port, before any reordering."""
    constants = {x.name: x for x in model.graph.initializer}
    result = {}
    for op in model.graph.node:
        if op.op_type == "MatMulInteger":
            w = numpy_helper.to_array(constants[op.input[1]])
            require(w.dtype == np.int8 and w.ndim == 2, "expected an i8[K,N] stock matrix")
            result[op.output[0]] = {"shape": w.shape, "sha256": sha256(w.tobytes()).hexdigest()}
    return result


def compare_weights(sites, packed, expected):
    """Cross-check each branch independently of the ordered reference and the swap codec."""
    found = {}
    for site in sites:
        bank, _ = packed[site.call]
        start = 0
        for port, width in zip(site.call.outputs, site.widths, strict=True):
            matrix = bank[start:start+width].T
            found[port] = {"shape": matrix.shape, "sha256": sha256(matrix.tobytes()).hexdigest()}
            start += width
        require(start == bank.shape[0], "unclaimed packed channels")
    require(found == expected, "the packed matrices differ from the stock export")


def orders():
    steps = json.loads((ROOT / "examples/gather/orders.json").read_text())
    result = {}
    for key, swaps in steps.items():
        depth = int(key)
        p = np.arange(depth, dtype=np.int64)
        for i, j in swaps:
            require(0 <= i < j < depth, "invalid order swap")
            p[i], p[j] = p[j], p[i]
        result[depth] = p
    return result


def rebuild(model, tables):
    """Reconstruct qorder's exact standard-operator variant for this export.

    No solver, original weights or generated ONNX artifact are distributed.
    The caller checks the serialized result against the deployment digest.
    """
    g = model.graph
    constants = {x.name: x for x in g.initializer}
    activations, indices, removed, nodes = {}, {}, set(), []
    for number, op in enumerate(g.node):
        if op.op_type == "MatMulInteger":
            a, name, zero, _ = op.input
            w = numpy_helper.to_array(constants[name])
            p = tables[w.shape[0]]
            if w.shape[0] not in indices:
                table = PREFIX + f"group_{number}_order"
                g.initializer.append(numpy_helper.from_array(p, table))
                indices[w.shape[0]] = table
            group = a, zero, w.shape[0]
            if group not in activations:
                grouped = PREFIX + f"group_{number}_x"
                nodes.append(helper.make_node("Gather", [a, indices[w.shape[0]]], [grouped], axis=-1))
                activations[group] = grouped
            op.input[0] = activations[group]
            op.input[1] = PREFIX + f"ordered_{number}"
            g.initializer.append(numpy_helper.from_array(w[p], op.input[1]))
            removed.add(name)
        nodes.append(op)
    del g.node[:]
    g.node.extend(nodes)
    for i in reversed(range(len(g.initializer))):
        if g.initializer[i].name in removed:
            del g.initializer[i]
    return model


def load(path, ordered=None):
    if ordered is None:
        model = rebuild(onnx.load(path, load_external_data=False), orders())
    else:
        with ordered.open("rb") as stream:
            require(file_digest(stream, "sha256").hexdigest() == ORDERED_SHA256,
                    "wrong file digest for qorder perm.onnx")
        model = onnx.load(ordered, load_external_data=False)
    require(sha256(model.SerializeToString()).hexdigest() == ORDERED_SHA256,
            "expected the pinned qorder perm.onnx deployment")
    onnx.checker.check_model(model)
    return model


@dataclass(frozen=True)
class Site:
    call: Call
    gathered: str
    indices: tuple
    weights: tuple

    @property
    def widths(self):
        return tuple(w.shape[0] for w in self.weights)


def extract(graph):
    """Establish exact ONNX dataflow, table ownership and supported types."""
    producers = {output: n for n in graph.nodes.values() for output in n.output}
    seen = set()
    sites = []

    def const(name, dtype):
        require(name in graph.constants, f"missing immutable initializer {name}")
        a = numpy_helper.to_array(graph.constants[name])
        require(a.dtype == dtype, f"unexpected initializer dtype at {name}")
        return a

    def info(name, elem, shape):
        require(name not in graph.info, f"unexpected existing cut metadata {name}")
        graph.info[name] = helper.make_tensor_value_info(name, elem, shape)

    for i in range(graph.geometry.layers):
        for kind, suffixes in FAMILIES.items():
            names = [f"/model/layers.{i}/{suffix}/MatMul_quant" for suffix in suffixes]
            require(all(name in graph.nodes for name in names), "missing projection node")
            ops = [graph.nodes[name] for name in names]
            require(all(op.op_type == "MatMulInteger" and len(op.input) == 4 and len(op.output) == 1
                        and not op.attribute for op in ops), "expected plain MatMulInteger projections")
            x = ops[0].input[0]
            require(x in producers, "missing activation gather")
            gather = producers[x]
            require(gather.op_type == "Gather" and len(gather.input) == 2 and len(gather.output) == 1
                    and attributes(gather) == {"axis": -1} and x.startswith(PREFIX) and x not in seen
                    and Counter(n.name for n in graph.users[x]) == Counter(names),
                    "expected a private shared last-axis activation gather")
            seen.add(x)
            raw, index = gather.input
            require(raw in producers, "missing activation quantizer")
            quant = producers[raw]
            require(quant.op_type == "DynamicQuantizeLinear" and len(quant.input) == 1 and not quant.attribute
                    and len(quant.output) == 3 and quant.output[0] == raw,
                    "expected a shared dynamic u8 activation")
            zero = quant.output[2]
            p = const(index, np.int64)
            require(p.ndim == 1 and 0 < p.size <= 65535 and np.array_equal(np.sort(p), np.arange(p.size)),
                    "invalid activation order")
            info(raw, TensorProto.UINT8, [None, None, p.size])
            info(x, TensorProto.UINT8, [None, None, p.size])
            info(zero, TensorProto.UINT8, [])
            info(quant.output[1], TensorProto.FLOAT, [])
            weights = []
            for op in ops:
                a, weight, az, wz = op.input
                w, z = const(weight, np.int8), const(wz, np.int8)
                require(a == x and az == zero and z.shape == () and z.item() == 0
                        and w.ndim == 2 and w.shape[0] == p.size and w.shape[1] > 0,
                        "inconsistent activation, weight or zero point")
                info(op.output[0], TensorProto.INT32, [None, None, w.shape[1]])
                weights.append(np.ascontiguousarray(w.T))
            call = Call(kind, i, (raw, zero), tuple(n.output[0] for n in ops))
            sites.append(Site(call, x, tuple(p.tolist()), tuple(weights)))
    counts = Counter(n.op_type for n in graph.nodes.values()
                     if n.op_type == "MatMulInteger" or n.output[0].startswith(PREFIX) and n.op_type == "Gather")
    require(counts == {"MatMulInteger": sum(len(s.weights) for s in sites), "Gather": len(sites)},
            "unaccounted projection site")
    return sites


def partition(model, geometry):
    # qorder's inserted Gather operations are unnamed. Name them after their
    # unique output for the existing partitioner's node index.
    for op in model.graph.node:
        if op.op_type == "Gather" and not op.name and op.output[0].startswith(PREFIX):
            op.name = op.output[0]
    graph = Graph(model, geometry)
    sites = extract(graph)
    cuts = Partition(graph, projections=[site.call for site in sites])
    require(all(n.op_type != "MatMulInteger" and not n.output[0].startswith(PREFIX)
                for group in cuts.groups for n in group), "projection or gather remained in ORT")
    return graph, sites, cuts
