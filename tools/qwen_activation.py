"""Replay a single frozen-scale U8 activation inside the complete ordered Qwen graph."""

from dataclasses import dataclass

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
import onnx
from onnx import helper as h, numpy_helper, TensorProto as T

from check_mlir import ROOT, require
from minilm_graph import exact, run, session
import qwen_inputs as q
from qwen_kernels import delta, digest, logit_summary
from reciprocal_proof import activation_proof, bits
from replay_divmul import execute, same


REPEAT = "Please repeat the word please exactly once."
POSITION = (0, 26, 4405)
OUTPUTS = ("logits", *q.QWEN.ports("present"))


@dataclass(frozen=True)
class Down:
    source: str
    code: str
    scale: str
    zero: str
    gathered: str
    projection: str
    weights: np.ndarray
    order: np.ndarray

    @property
    def types(self):
        k, n = self.weights.shape
        return {self.source: (T.FLOAT, [1, None, k]), self.code: (T.UINT8, [1, None, k]),
                self.gathered: (T.UINT8, [1, None, k]), self.scale: (T.FLOAT, []), self.zero: (T.UINT8, []),
                self.projection: (T.INT32, [1, None, n])}


def down(model, layer):
    """Follow edges back from down_proj to the original, pre-Gather U8 quantizer."""
    producers = {output: op for op in model.graph.node for output in op.output if output}
    fields = {f.name: f for f in model.graph.initializer}
    name = f"/model/layers.{layer}/mlp/down_proj/MatMul_quant"
    (mm,) = [op for op in model.graph.node if op.name == name]
    require(mm.op_type == "MatMulInteger" and len(mm.input) == 4 and len(mm.output) == 1,
            "unexpected down projection")
    g = producers[mm.input[0]]
    require(g.op_type == "Gather" and len(g.input) == 2 and len(g.output) == 1
            and len(g.attribute) == 1 and g.attribute[0].name == "axis" and g.attribute[0].i == -1,
            "unexpected Gather axis")
    dql = producers[g.input[0]]
    require(dql.op_type == "DynamicQuantizeLinear" and len(dql.input) == 1 and len(dql.output) == 3
            and dql.output[0] == g.input[0] and dql.output[2] == mm.input[2], "unexpected activation path")
    w, z, order = (numpy_helper.to_array(fields[n]) for n in (mm.input[1], mm.input[3], g.input[1]))
    require(w.dtype == z.dtype == np.int8 and z.shape == () and int(z) == 0 and w.ndim == 2
            and order.dtype == np.int64 and np.array_equal(np.sort(order), np.arange(w.shape[0])),
            "expected symmetric S8 weight and a permutation")
    return Down(dql.input[0], *dql.output, g.output[0], mm.output[0], w, order)


def instrument(model, ports, replace=None, *, index=None):
    """Tap ports, optionally injecting a full tensor or a one-byte ScatterND."""
    graph = model.graph
    size = len(graph.output)
    extra = len(graph.input)
    count = len(graph.initializer)
    where = None
    scatter = False
    try:
        if replace is not None:
            where = next(i for i, n in enumerate(graph.node) if n.output[0] == replace)
            graph.node[where].output[0] = "before_replacement"
            if index is None:
                graph.input.append(h.make_tensor_value_info(replace, *ports.types[replace]))
            else:
                require(replace == ports.code and len(index) == 3, "expected one activation index")
                graph.input.append(h.make_tensor_value_info("new_byte", T.UINT8, [1]))
                graph.initializer.append(numpy_helper.from_array(np.array([index], np.int64), "byte_index"))
                graph.node.insert(where + 1, h.make_node(
                    "ScatterND", ["before_replacement", "byte_index", "new_byte"], [replace], name="patch_one_byte"))
                scatter = True
            graph.output.append(h.make_tensor_value_info("before_replacement", *ports.types[replace]))
        for name, (dtype, shape) in ports.types.items():
            graph.output.append(h.make_tensor_value_info(name, dtype, shape))
        onnx.checker.check_model(model)
        return session(model)
    finally:
        del graph.output[size:], graph.input[extra:], graph.initializer[count:]
        if where is not None:
            if scatter:
                del graph.node[where + 1]
            graph.node[where].output[0] = replace


def compare(left, right, names=OUTPUTS):
    for name in names:
        exact(name, left[name], right[name])


def report(state, tokenizer):
    logits = logit_summary(state["logits"])
    return {**logits, "first": tokenizer.decode([logits["token"]]),
            "cache_sha256": digest(np.stack([state[k] for k in OUTPUTS[1:]]))}


def quantizer(mode, d):
    require(mode in ("dynamic", "frozen", "barrier", "reciprocal"), "unknown quantizer mode")

    @jax.jit
    def quantize(x, z, *scale):
        divisor = scale[0] if scale else jnp.float32(d)
        if mode == "barrier":
            divisor = lax.optimization_barrier(divisor)
        denom = lax.broadcast_in_dim(divisor, x.shape, ())
        if mode == "reciprocal":
            y = lax.mul(x, lax.div(lax.full_like(x, 1), denom))
        else:
            y = lax.div(x, denom)
        r = lax.round(y, lax.RoundingMethod.TO_NEAREST_EVEN)
        shifted = lax.add(r, lax.broadcast_in_dim(z.astype(jnp.float32), x.shape, ()))
        return y, lax.clamp(jnp.float32(0), shifted, jnp.float32(255)).astype(jnp.uint8)

    return quantize


def compile_activation(x, d, z, original, backend, folder):
    """Check the complete quotient and byte tensors, including all unchanged positions."""
    require(x.dtype == d.dtype == np.float32 and d.shape == () and np.isfinite(x).all()
            and np.isfinite(d) and float(d) > 0 and z.shape == () and z.dtype == np.uint8,
            "expected a finite activation and scalar quantization parameters")

    def convert(y):
        return np.clip(np.rint(y) + int(z), 0, 255).astype(np.uint8)

    quotient, product = x / d, x * (np.float32(1) / d)
    direct, alternate = convert(quotient), convert(product)
    exact("direct DQL decomposition", direct, original)
    compiled, profiles = {}, {}
    for mode in ("dynamic", "frozen", "barrier", "reciprocal"):
        args = (x, z, d) if mode in ("dynamic", "reciprocal") else (x, z)
        for engine, (y, code) in execute(folder, mode, quantizer(mode, d), args, backend).items():
            if same(y, quotient) and same(code, direct):
                profile = "direct"
            elif same(y, product) and same(code, alternate):
                profile = "reciprocal32"
            else:
                raise ValueError("unclassified compiled DQL arithmetic")
            if mode == "dynamic" or (engine == "interpreter" and mode != "reciprocal"):
                require(profile == "direct", "unexpected dynamic quotient change")
            if mode == "reciprocal" and not same(quotient, product):
                require(profile == "reciprocal32", "unexpected reciprocal result")
            key = engine + "_" + mode
            profiles[key] = profile
            if engine != "interpreter":
                compiled.setdefault(profile, (key, y, code))
    return compiled, profiles


def activation(model, tokenizer, backend, root):
    """Inject actual CPU output bytes, then independently reproduce all 49 results by ScatterND."""
    root.mkdir()
    ports = down(model, 7)
    ids = q.encode(tokenizer, REPEAT)
    feed = q.inputs(q.QWEN, ids, q.QWEN.empty(), 0)
    baseline = run(session(model), feed)
    state = run(instrument(model, ports), feed)
    compare(state, baseline)
    x, old, d, z = (state[n] for n in (ports.source, ports.code, ports.scale, ports.zero))
    require(x.shape == (1, 27, 4864), "unexpected activation geometry")
    compiled, profiles = compile_activation(x, d, z, old, backend, root)
    require(set(compiled) == {"direct", "reciprocal32"}, "missing an executable activation profile")
    _, y, a = compiled["direct"]
    _, product, b = compiled["reciprocal32"]
    changes = np.argwhere(a != b).tolist()
    require(changes == [list(POSITION)], f"host did not reproduce pinned one-byte prefill: {changes[:3]}")
    proof = activation_proof(x[POSITION], d, z, int(a[POSITION]), int(b[POSITION]))
    require(proof == (ROOT / "examples/reciprocal/Activation.lean").read_text(),
            "host did not reproduce the exact activation witness")
    (root / "Activation.lean").write_text(proof)
    np.savez(root / "inputs.npz", x=x, d=d, z=z)
    # A full-tensor substitution uses the actual code array from each equivalence class.
    inject = instrument(model, ports, ports.code)
    results = {}
    for label, (_, _, code) in compiled.items():
        actual = run(inject, {**feed, ports.code: code})
        compare(actual, state, (ports.source, ports.scale, ports.zero))
        exact("unmodified DQL", actual["before_replacement"], old)
        exact("activation replacement", actual[ports.code], code)
        exact("gathered activation", actual[ports.gathered], code[..., ports.order])
        results[label] = actual
    del inject
    compare(results["direct"], baseline)
    overwrite = instrument(model, ports, ports.code, index=POSITION)
    for label, (_, _, code) in compiled.items():
        patched = run(overwrite, {**feed, "new_byte": np.array([code[POSITION]], np.uint8)})
        compare(patched, results[label], (*OUTPUTS, *ports.types, "before_replacement"))
    del overwrite
    # Account for the Gather between the raw DQL coordinate and the i32 dot.
    (position,) = np.flatnonzero(ports.order == POSITION[2])
    before, after = results["direct"], results["reciprocal32"]
    expected = before[ports.projection].copy()
    difference = int(b[POSITION]) - int(a[POSITION])
    expected[POSITION[:2]] += difference * ports.weights[position].astype(np.int32)
    exact("one activation projected across columns", after[ports.projection], expected)
    return {"prompt": REPEAT, "input_ids": ids, "source": ports.source, "shape": x.shape,
            "source_sha256": digest(x), "zero": int(z), "scale_bits": bits(d), "input_bits": bits(x[POSITION]),
            "reciprocal_bits": bits(np.float32(1) / d), "quotient_bits": bits(y[POSITION]),
            "product_bits": bits(product[POSITION]), "code": [int(a[POSITION]), int(b[POSITION])],
            "coordinate": POSITION, "ordered_input": int(position), "codes": x.size, "code_changes": len(changes),
            "quotient_changes": delta(y, product)["bits_changed"], "projection_changes": int(
                np.count_nonzero(expected != before[ports.projection])), "profiles": profiles,
            "kernel_replay": True, "scatter_controls": 2, "full_outputs_checked_per_control": len(OUTPUTS),
            "prefill": {k: {"compiled": compiled[k][0], "bytes_sha256": digest(compiled[k][2]), **report(v, tokenizer)}
                        for k, v in results.items()}, "logits": delta(before["logits"], after["logits"])}
