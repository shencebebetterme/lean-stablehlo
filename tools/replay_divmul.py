#!/usr/bin/env python3
"""Contrast signed reciprocal products, explicit broadcasts and f32 quantization on CPU."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

from attention_cpu import compile_cpu, engines, versions
from check_mlir import require
from replay_qkv import interpret, lower


def reciprocal_product(rank, mode, decision):
    """Materialize every broadcast axis before elementwise StableHLO operations."""
    require(mode in ("original", "divide", "preserve", "select"), "unknown reciprocal rewrite")

    @jax.jit
    def program(x, d):
        full = (1,) * max(rank - 1, 0) + x.shape

        def expand(v):
            return lax.broadcast_in_dim(v, full, (len(full) - 1,))

        if mode == "divide":
            result = lax.div(x, d)
        elif mode == "preserve":
            result = lax.div(expand(x), expand(d))
        else:
            one = lax.broadcast_in_dim(jnp.ones((1,) * rank, x.dtype), full, tuple(range(rank)))
            wide = expand(d)
            if mode == "select":
                unit = lax.bitwise_or(lax.eq(wide, one), lax.eq(wide, lax.neg(one)))
                fraction = lax.select(unit, wide, lax.full_like(wide, 0))
            else:
                fraction = lax.div(one, wide)
            result = lax.mul(fraction, expand(x))
        return (result, jnp.argmax(result)) if decision else (result,)

    return program


def same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def execute(folder, stem, fn, args, backend):
    """All three consumers receive the identical serialized StableHLO."""
    data = lower(fn, *args).encode()
    (folder / f"{stem}.mlir").write_bytes(data)
    observed = {"interpreter": interpret(data, *args)}
    for engine in engines(backend):
        run = compile_cpu(data, engine, folder / f"{stem}_{engine}", capture_flow=True)
        observed[engine] = run(*args)
    return observed


def ort_control(folder, name, x, d, rank, decision):
    """Optional ONNX DivMulFusion control. Keep the optimized files for inspection."""
    import onnx
    from onnx import helper as h
    import onnxruntime as ort

    dt = h.np_dtype_to_tensor_dtype(x.dtype)
    one = onnx.numpy_helper.from_array(np.ones((1,) * rank, x.dtype), "one")
    inputs = [h.make_tensor_value_info(n, dt, [None]) for n in ("x", "d")]
    outputs = [h.make_tensor_value_info("y", dt, [None] * max(1, rank))]
    nodes = [h.make_node("Div", ["one", "d"], ["inverse"]), h.make_node("Mul", ["inverse", "x"], ["y"])]
    if decision:
        nodes.append(h.make_node("ArgMax", ["y"], ["token"], axis=0, keepdims=0))
        outputs.append(h.make_tensor_value_info("token", onnx.TensorProto.INT64, []))
    graph = h.make_graph(nodes, name, inputs, outputs, [one])
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 14)], ir_version=9)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, folder / f"{name}.onnx")
    for policy in ("off", "all", "skip"):
        path = folder / f"{name}_{policy}.onnx"
        settings = ort.SessionOptions()
        settings.intra_op_num_threads = settings.inter_op_num_threads = 1
        settings.log_severity_level = 3
        settings.optimized_model_filepath = str(path)
        settings.graph_optimization_level = (ort.GraphOptimizationLevel.ORT_DISABLE_ALL if policy == "off"
                                             else ort.GraphOptimizationLevel.ORT_ENABLE_ALL)
        session = ort.InferenceSession(model.SerializeToString(), settings, providers=["CPUExecutionProvider"],
                                       disabled_optimizers={"DivMulFusion"} if policy == "skip" else set())
        values = session.run(None, {"x": x, "d": d})
        ops = [n.op_type for n in onnx.load(path).graph.node]
        yield policy, values, ops


def cases():
    for dtype in (np.int32, np.int64):
        x, d = np.indices((256, 256), dtype=dtype) - 128
        domain = d != 0
        yield "sweep", x[domain], d[domain], 0
        yield "winner", np.array([1, 5], dtype), np.array([1, 2], dtype), 0
        yield "rank", np.array([4, 8], dtype), np.array([2, 4], dtype), 3
    yield "high_bits", np.array([1, -1, 2**34 + 5], np.int64), np.array([2**34 + 1, -2**34 - 1, 3], np.int64), 0
    yield "fraction", np.array([5], np.float32), np.array([3], np.float32), 0
    yield "rank", np.array([4, 8], np.float32), np.array([2, 4], np.float32), 3


def trunc(x, d):
    """Exact in these input ranges. Python and NumPy integer // round down for mixed signs."""
    return np.sign(x) * np.sign(d) * (np.abs(x) // np.abs(d))


def describe(outputs):
    y = outputs[0]
    info = {"shape": list(y.shape), "dtype": y.dtype.name, "sha256": sha256(y.tobytes()).hexdigest()}
    if y.size <= 3:
        info["values"] = y.tolist()
        if y.dtype == np.float32:
            info["bits"] = [f"0x{v:08x}" for v in y.view(np.uint32).ravel()]
    if len(outputs) == 2:
        info["argmax"] = int(outputs[1])
    return info


def divmul(folder, backend, onnx_control):
    tests = {}
    for label, x, d, rank in cases():
        name = x.dtype.name + "_" + label
        decide = label == "winner"
        integer = x.dtype.kind == "i"
        divide = trunc if integer else np.divide
        orig, alt = divide(np.ones((1,) * rank, x.dtype), d) * x, divide(x, d)
        diff = orig.ravel() != alt
        if integer:
            require(np.array_equal(diff, (np.abs(d) > 1) & (np.abs(d) <= np.abs(x))),
                    "unexpected integer change outside the signed criterion")
        if label == "sweep":
            require(x.size == 65280 and int(diff.sum()) == 32257, "wrong signed-byte domain")
        if label == "fraction":
            require(int(orig.view(np.uint32)[0]) == 0x3FD55556 and int(alt.view(np.uint32)[0]) == 0x3FD55555,
                    "wrong binary32 witness")

        def wanted(y):
            return (y, np.asarray(np.argmax(y), np.int64)) if decide else (y,)

        options = {"original": wanted(orig), "divide": wanted(alt)}
        if rank:
            options["preserve"] = wanted(alt.reshape(orig.shape))
        if integer:
            options["select"] = wanted(orig)
        result = {"elements": x.size, "value_changes": int(diff.sum()), "rank_changed": orig.shape != alt.shape,
                  "inputs_sha256": [sha256(v.tobytes()).hexdigest() for v in (x, d)], "stablehlo": {}}
        np.savez(folder / f"{name}.npz", x=x, d=d)
        for mode, expected in options.items():
            results = execute(folder, name + "_" + mode, reciprocal_product(rank, mode, decide), (x, d), backend)
            for engine, actual in results.items():
                require(all(same(a, b) for a, b in zip(actual, expected, strict=True)),
                        f"{engine} unexpectedly changed {name} {mode}")
            result["stablehlo"][mode] = describe(expected)
        if onnx_control:
            result["onnx"] = {}
            for policy, actual, ops in ort_control(folder, name, x, d, rank, decide):
                matches = [k for k in ("original", "divide")
                           if all(same(a, b) for a, b in zip(actual, options[k], strict=True))]
                require(matches and (policy == "all" or "original" in matches), "unclassified ONNX output")
                result["onnx"][policy] = {"matches": matches, "nodes": ops, **describe(actual)}
        tests[name] = result
    return tests


def quantizer(mode, d):
    """Either an outer x,d grid or one scalar denominator. Both intermediate and i8 are outputs."""
    require(mode in ("dynamic", "frozen", "barrier", "reciprocal"), "unknown f32 quantization mode")

    @jax.jit
    def quantize(x, *inputs):
        divisor = inputs[0] if inputs else jnp.asarray(d)
        if mode == "barrier":
            divisor = lax.optimization_barrier(divisor)
        shape = x.shape + divisor.shape
        denominator = lax.broadcast_in_dim(divisor, shape, (1,) if divisor.ndim else ())
        numerator = lax.broadcast_in_dim(x, shape, (0,))
        if mode == "reciprocal":
            y = lax.mul(numerator, lax.div(lax.full_like(numerator, 1), denominator))
        else:
            y = lax.div(numerator, denominator)
        r = lax.round(y, lax.RoundingMethod.TO_NEAREST_EVEN)
        return y, lax.clamp(jnp.float32(-128), r, jnp.float32(127)).astype(jnp.int8)

    return quantize


def quantization(folder, backend):
    reports = {}
    x = np.arange(-128, 128, dtype=np.float32)
    for label, d in (("grid", np.arange(1, 128, dtype=np.float32)),
                     *((str(n), np.array(n, np.float32)) for n in (3, 14, 30))):
        row = x[:, None] if d.ndim else x
        direct = row / d
        product = row * (np.float32(1) / d)
        base = np.rint(direct).astype(np.int8)
        alt = np.rint(product).astype(np.int8)
        indices = np.argwhere(base != alt)
        changed = [[int(x[i[0]]), int(d[i[1]] if d.ndim else d), int(base[tuple(i)]), int(alt[tuple(i)])]
                   for i in indices]
        diff = int(np.count_nonzero(direct.view(np.uint32) != product.view(np.uint32)))
        if label == "grid":
            require(diff == 7886 and changed == [[-91, 14, -6, -7], [-75, 30, -2, -3], [75, 30, 2, 3], [91, 14, 6, 7]],
                    "unexpected f32 reciprocal grid")
        item = {"elements": direct.size, "reciprocal_changes": diff, "code_changes": changed, "observed": {}}
        for mode in ("dynamic", "frozen", "barrier", "reciprocal"):
            args = (x, d) if mode in ("dynamic", "reciprocal") else (x,)
            values = execute(folder, f"q{label}_{mode}", quantizer(mode, d), args, backend)
            for engine, (y, q) in values.items():
                profile = ("direct" if same(y, direct) and same(q, base) else
                           "reciprocal" if same(y, product) and same(q, alt) else "unknown")
                required = ("reciprocal" if mode == "reciprocal" else
                            "direct" if mode == "dynamic" or engine == "interpreter" else None)
                require(profile != "unknown" and (required is None or profile == required),
                        f"unexpected arithmetic for {engine} q{label}_{mode}")
                item["observed"][engine + "_" + mode] = profile
        reports[label] = item
    return reports


def replay(args, folder):
    report = {"versions": versions(args.backend), "stablehlo_consumers": ["interpreter", *engines(args.backend)]}
    if args.onnx:
        import onnx
        import onnxruntime as ort

        report["versions"].update(onnx=onnx.__version__, onnxruntime=ort.__version__)
    with jax.enable_x64():
        report["divmul"] = divmul(folder, args.backend, args.onnx)
        report["quantize"] = quantization(folder, args.backend)
    (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    for key, result in report["divmul"].items():
        extra = f" ORT all={result['onnx']['all']['matches']}" if args.onnx else ""
        print(f"{key}: interpreter and {args.backend} OK, forced direct changes "
              f"{result['value_changes']}/{result['elements']} values, rank change={result['rank_changed']}{extra}")
    for key, result in report["quantize"].items():
        print(f"f32 d={key} reciprocal changes {result['reciprocal_changes']}/{result['elements']} quotients, "
              f"{len(result['code_changes'])} i8 values, frozen",
              {e: result["observed"][e + "_frozen"] for e in report["stablehlo_consumers"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("xla", "iree", "both"), default="xla")
    parser.add_argument("--onnx", action="store_true", help="also execute an ONNX Runtime CPU control")
    parser.add_argument("--out", type=Path, help="fresh directory for MLIR, HLO, VMFB, Flow and reports")
    args = parser.parse_args()
    if args.out:
        args.out.mkdir(parents=True)
        replay(args, args.out)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            replay(args, Path(tmp))


if __name__ == "__main__":
    main()
