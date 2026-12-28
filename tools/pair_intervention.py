"""Isolate a single integer clipping event in the complete ordered Qwen graph."""

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

from attention_gate import digest
from check_mlir import ROOT, require
from minilm_graph import exact, run, session
from proof_gate import require_kernel


TARGET = (7, "output")
INDEX = (0, 0, 490)


def block(items, size):
    return "[" + ",\n    ".join("[" + ", ".join(items[i:i + size]) + "]"
                              for i in range(0, len(items), size)) + "].flatten"


def transcript(x, w, z, before, after, *, full=False):
    """Emit decimal literals from captured U8 and I8 values only."""
    require(x.dtype == np.uint8 and w.dtype == np.int8 and x.shape == w.shape == (896,), "wrong witness row")
    pairs = (x.astype(np.int64) * w).reshape(-1, 2).sum(axis=1)
    clipped = np.clip(pairs, -32768, 32767)
    require(np.flatnonzero(pairs != clipped).tolist() == [145], "expected exactly one clipping event")
    s = int(w.sum())
    z = int(z)
    a, b = w[290:292].tolist()
    u, v = x[290:292].tolist()
    require(int(pairs.sum()) - z * s == before and int(clipped.sum()) - z * s == after, "different row values")
    if full:
        tuples = [f"({left},{right},{i},{j})" for (left, right), (i, j) in
                  zip(x.reshape(-1, 2).tolist(), w.reshape(-1, 2).tolist(), strict=True)]
        source = f"""set_option maxRecDepth 8000
set_option maxHeartbeats 4000000

def rows : List (UInt8 × UInt8 × Int8 × Int8) :=
  {block(tuples, 8)}

def raw := rows.map fun (u,v,a,b) => Narrow.madd u v a b
def coeffSum := (rows.map fun (_,_,a,b) => a.toInt+b.toInt).sum"""
    else:
        source = f"""/- Captured raw pair sums at Qwen layer 7 o_proj, token 0, channel 490.
   Replaying the transcript checks the correction, the single clipping event
   and both outputs. The model run separately regenerates every pair from bytes. -/
def raw : List Int :=
  {block(list(map(str, pairs.tolist())), 16)}

def coeffSum : Int := {s}"""
    raw, narrow = int(pairs[145]), int(clipped[145])
    text = f"""import StableHLO.GatherCensus
open StableHLO.Gather

{source}

theorem corrected : raw.length = 448 ∧ coeffSum = {s} ∧ raw.sum - {z} * coeffSum = {int(before)} ∧
    (raw.map Narrow.clip).sum - {z} * coeffSum = {int(after)} := by decide +kernel

theorem checked : raw[145]? = some ({raw}) ∧
    (raw.filter fun v => decide (v < -32768 ∨ 32767 < v)) = [{raw}] ∧
    Narrow.madd {u} {v} ({a}) ({b}) = {raw} ∧
    Narrow.partialSum {u} {v} ({a}) ({b}) = {narrow} := by decide +kernel

#print axioms checked
"""
    if not full:
        require(text == (ROOT / "examples/census/Intervention.lean").read_text(), "changed transcript")
    return text, {"zero": z, "weight_sum": s, "activation": [u, v], "weights": [a, b],
                  "k": [290, 291], "pair": raw, "i16": narrow, "wide": int(before), "narrow": int(after),
                  "activation_sha256": digest(x.tobytes()), "coefficients_sha256": digest(w.tobytes())}


def scatter(graph, name, shape):
    """Keep every full-graph projection. Only one scalar may be overwritten."""
    model = graph.model
    g = model.graph
    i = next(j for j, n in enumerate(g.node) if name in n.output)
    require(g.node[i].op_type == "MatMulInteger" and list(g.node[i].output) == [name],
            "expected the selected integer projection")
    g.node[i].output[0] = "before_scalar"
    g.initializer.append(numpy_helper.from_array(np.array([INDEX], np.int64), "scalar_location"))
    g.input.append(helper.make_tensor_value_info("new_i32", TensorProto.INT32, [1]))
    g.node.insert(i + 1, helper.make_node("ScatterND", ["before_scalar", "scalar_location", "new_i32"],
                                         [name], name="overwrite_one_integer"))
    g.output.extend(helper.make_tensor_value_info(port, TensorProto.INT32, list(shape))
                    for port in ("before_scalar", name))
    try:
        onnx.checker.check_model(model)
        return session(model)
    finally:
        del g.node[i + 1], g.initializer[-1], g.input[-1], g.output[-2:]
        g.node[i].output[0] = name


def isolate(graph, feed, ref, changed, call, bank, root, *, prove_bytes):
    name = call.outputs[0]
    x, z = (ref[n] for n in call.inputs)
    old = ref[name]
    expected = old.copy()
    expected[INDEX] = changed[name][INDEX]
    exact("isolated projection change", changed[name], expected)
    args = (x[INDEX[:2]], bank.packed[INDEX[2]], z, old[INDEX], expected[INDEX])
    lean, witness = transcript(*args)
    require_kernel(lean, "checked")
    (root / "Intervention.lean").write_text(lean)
    if prove_bytes:
        full, _ = transcript(*args, full=True)
        require_kernel(full, "checked")
        (root / "Operands.lean").write_text(full)
    model = scatter(graph, name, old.shape)
    for state in (ref, changed):
        result = run(model, {**feed, "new_i32": np.array([state[name][INDEX]], np.int32)})
        exact("original tensor", result["before_scalar"], old)
        exact("one scalar", result[name], state[name])
        for port in graph.outputs:
            exact("scalar control " + port, result[port], state[port])
    return {**witness, "static": bank.audits["packed"], "name": name, "index": INDEX, "changed": 1, "elements": int(old.size),
            "kernel_replay": True, "full_operands_kernel_replay": prove_bytes,
            "scatter_controls": 2, "full_outputs_checked_per_control": len(graph.outputs)}
