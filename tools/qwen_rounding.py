"""Certify an exact score and substitute a single binary32 value in Qwen."""

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from check_mlir import require
from minilm_graph import exact, run, session
from gqa_score import rounded
from qwen_graph import Call
from qwen_kernels import bits, delta, digest, logit_summary


LAYER = 2
INDEX = (0, 7, 16, 15)


def value(word):
    return np.uint32(word).view(np.float32)


def instrument(graph, layer, index, shape):
    """Insert exactly one ScatterND after the chosen MatMul in the full graph.

    Keep all original nodes, including both MatMuls. Tap the immediate
    quantizer to track amplification through softmax, PV and projection.
    """
    model = graph.model
    target = graph.layers[layer]
    attention = f"/model/layers.{layer}/self_attn/"
    quantizer = graph.nodes[attention + "Reshape_7_output_0_QuantizeLinear"]
    require(quantizer.op_type == "DynamicQuantizeLinear", "expected projection quantizer")
    codes, scale, zero = quantizer.output
    extra = [
        helper.make_tensor_value_info("unmodified_score", TensorProto.FLOAT, shape),
        graph.info[target.scores], graph.info[target.probabilities], graph.info[target.product],
        helper.make_tensor_value_info(codes, TensorProto.UINT8, [shape[0], shape[2], graph.geometry.heads *
                                                               graph.geometry.width]),
        helper.make_tensor_value_info(scale, TensorProto.FLOAT, []),
        helper.make_tensor_value_info(zero, TensorProto.UINT8, []),
    ]
    g = model.graph
    j = next(i for i, node in enumerate(g.node) if target.scores in node.output)
    require(g.node[j].op_type == "MatMul", "expected the attention score MatMul")
    g.node[j].output[0] = "unmodified_score"
    g.initializer.append(numpy_helper.from_array(np.array([index], np.int64), "target_index"))
    g.input.append(helper.make_tensor_value_info("new_scalar", TensorProto.FLOAT, [1]))
    g.output.extend(extra)
    g.node.insert(j + 1, helper.make_node("ScatterND", ["unmodified_score", "target_index", "new_scalar"],
                                         [target.scores], name="isolate_one_score"))
    try:
        onnx.checker.check_model(model)
        return session(model), (codes, scale, zero)
    finally:
        del g.node[j + 1], g.initializer[-1], g.input[-1], g.output[-len(extra):]
        g.node[j].output[0] = target.scores


def scale_only(graph, name):
    """In an independent copy of the original graph, expose only the scale."""
    model = graph.model
    quantizer = next(n for n in model.graph.node if name in n.output)
    require(quantizer.op_type == "DynamicQuantizeLinear" and quantizer.output[1] == name,
            "expected the activation scale port")
    quantizer.output[1] = "unmodified_scale"
    model.graph.input.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, []))
    try:
        onnx.checker.check_model(model)
        return session(model)
    finally:
        del model.graph.input[-1]
        quantizer.output[1] = name


def replace_one(graph, feed, reference, kernels):
    """Fixed diagnostic selected by the two-stage intervention on the reference CPU."""
    layer = graph.layers[LAYER]
    scores = reference[layer.scores]
    head = INDEX[1] // graph.geometry.groups
    x = reference[layer.query]
    y = reference[layer.key][:, ::graph.geometry.groups]
    exact("repeated key", np.repeat(y, graph.geometry.groups, axis=1), reference[layer.key])
    lhs = x[INDEX[:3]]
    rhs = y[INDEX[0], head, :, INDEX[3]]
    word, total, proof = rounded(lhs, rhs)
    if kernels.directory:
        (kernels.directory / "score.lean").write_text(proof)
    call = Call("qk", LAYER, (layer.query, layer.key), (layer.scores,))
    words = {"ort": int(bits(scores[INDEX])), "nearest": word}
    for plan in ("original", "grouped"):
        actual = kernels.product(call, x, y, plan)
        words[plan] = int(bits(actual[INDEX]))
    executor, (codes, scale, zero) = instrument(graph, LAYER, INDEX, list(scores.shape))
    results, observations = {}, {}
    base = None
    for label, code in words.items():
        if code in results:
            continue
        state = run(executor, {**feed, "new_scalar": np.array([value(code)], np.float32)})
        exact("untouched dot", state["unmodified_score"], scores)
        expected = scores.copy()
        expected[INDEX] = value(code)
        exact("one score substitution", state[layer.scores], expected)
        if label == "ort":
            for name in graph.outputs:
                exact("no-op intervention " + name, state[name], reference[name])
            base = state
        changed = state[codes] != base[codes]
        changes = np.argwhere(changed)
        result = {"scalar_bits": f"{code:08x}", "value": float(value(code)),
                  "changed_scalars": int(code != words["ort"]), **logit_summary(state["logits"]),
                  "softmax": delta(state[layer.probabilities], base[layer.probabilities]),
                  "pv": delta(state[layer.product], base[layer.product]),
                  "projection_codes_changed": len(changes),
                  "scale_bits": f"{bits(state[scale]):08x}", "zero_point": int(state[zero])}
        if len(changes):
            first = tuple(map(int, changes[0]))
            result.update(first_code={"index": first, "old": int(base[codes][first]),
                                      "new": int(state[codes][first])})
        results[code] = result
        observations[code] = (state[scale], {k: state[k] for k in graph.outputs})
    del executor
    # Replay the observed quantizer scale in an otherwise unchanged model.
    # This test changes no scores. If the scale alone accounts for the score
    # intervention, all logits and all present K/V buffers must match it.
    replay = scale_only(graph, scale)
    for code, (observed, outputs) in observations.items():
        state = run(replay, {**feed, scale: observed})
        same = all(state[k].tobytes() == x.tobytes() and state[k].shape == x.shape
                   and state[k].dtype == x.dtype for k, x in outputs.items())
        if code == words["ort"]:
            require(same, "scale-only no-op changed model outputs")
        results[code].update(scale_only_outputs_equal=same, scale_only_token=logit_summary(state["logits"])["token"])
    return {"layer": LAYER, "output": INDEX, "kv_head": head, "left_sha256": digest(lhs),
            "right_sha256": digest(rhs), "exact": total, "kernel_replay": True,
            "sources": {k: f"{v:08x}" for k, v in words.items()}, "runs": list(results.values())}
