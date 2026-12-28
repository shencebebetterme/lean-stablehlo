"""Re-quantize all Qwen BF16 projections in XLA and IREE, then inspect every changed byte."""

from collections import defaultdict
from hashlib import sha256
import json
import re

import jax
from jax import lax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import onnx
from onnx import numpy_helper
from safetensors import safe_open

from attention_cpu import compile_cpu, engines
from check_mlir import require
import qwen_inputs as q
from qwen_ordered import orders
from replay_qkv import lower


REPO = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
FILE = "model.safetensors"
FILES = {FILE: (988097824, "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe")}
OP = re.compile(r"/model/layers\.([0-9]+)/(self_attn/[qkov]|mlp/(?:down|up|gate))_proj/MatMul_quant")
PROFILES = ("direct", "reciprocal32", "division64", "ideal")
MODES = ("dynamic", "frozen", "barrier", "reciprocal", "division64", "ideal")


def fetch(args):
    if args.source:
        q.check_file(args.source, FILE, FILES)
        return args.source
    return q.fetch(args.cache, FILE, args.download, repo=REPO, revision=REVISION, files=FILES)


def weight_name(node):
    match = OP.fullmatch(node.name)
    require(match and node.op_type == "MatMulInteger" and not node.domain and len(node.input) == 4,
            "unexpected projection site")
    return f"model.layers.{match[1]}.{match[2].replace('/', '.')}_proj.weight"


def projections(stock):
    """Associate the public BF16 parameters with real transposed ONNX [K,N] bytes."""
    model = onnx.load(stock, load_external_data=False)
    fields = {f.name: f for f in model.graph.initializer}
    result = {}
    for op in model.graph.node:
        if op.op_type != "MatMulInteger":
            continue
        name = weight_name(op)
        prefix = op.input[1].removesuffix("_quantized")
        require(name not in result and op.input[1] == prefix + "_quantized"
                and op.input[3] == prefix + "_zero_point", "ambiguous weight or zero point")
        w, s, z = (numpy_helper.to_array(fields[prefix + suffix]) for suffix in ("_quantized", "_scale", "_zero_point"))
        require(w.dtype == z.dtype == np.int8 and w.ndim == 2 and s.dtype == np.float32
                and s.shape == z.shape == () and int(z) == 0 and np.isfinite(s) and float(s) > 0,
                "expected symmetric per-tensor S8 weights")
        result[name] = (w, s)
    require(len(result) == 168, "missing projection matrices")
    return result


def lower_weights(mode, w, factors):
    """The input is real bf16[G,N,K], the output is flattened per projection as i8[G,K,N]."""
    require(mode in MODES, "unknown quantization mode")
    frozen = mode in ("frozen", "barrier")

    @jax.jit
    def project(words, *args):
        scale = jnp.asarray(factors) if frozen else args[0]
        if mode == "barrier":
            scale = lax.optimization_barrier(scale)
        dtype = jnp.float64 if mode in ("ideal", "division64") else jnp.float32
        x = words.astype(dtype)
        divisor = lax.broadcast_in_dim(scale.astype(dtype), x.shape, (0,))
        if mode == "ideal":
            x = x * dtype(127)
        if mode == "reciprocal":
            y = lax.mul(x, lax.div(lax.full_like(x, dtype(1)), divisor))
        else:
            y = lax.div(x, divisor)
        rounded = lax.round(y, lax.RoundingMethod.TO_NEAREST_EVEN)
        clipped = lax.clamp(dtype(-127), rounded, dtype(127))
        return lax.transpose(clipped.astype(jnp.int8), (0, 2, 1))

    args = (w,) if frozen else (w, factors)
    with jax.enable_x64():
        return lower(project, *args).encode(), args


def expected(words, scale, peak):
    """Independent host comparisons. The direct profile must reproduce every deployed byte."""
    x = words.astype(np.float32)

    def code(value):
        return np.clip(np.rint(value), -127, 127).astype(np.int8).T.copy()

    return {"direct": code(x / scale), "reciprocal32": code(x * (np.float32(1) / scale)),
            "division64": code(x.astype(np.float64) / float(scale)),
            "ideal": code(x.astype(np.float64) * 127 / float(peak))}


def locations(name, words, scale, peak, direct, other, profile, inverse):
    """Emit coordinates in the original ONNX K,N order and the ordered deployment."""
    for i, j in zip(*np.nonzero(direct != other), strict=True):
        yield {"profile": profile, "name": name, "input": int(i), "output": int(j),
               "reordered_input": int(inverse[i]), "bf16": int(words[j, i].view(np.uint16)),
               "peak": int(peak.view(np.uint32)) >> 16, "scale": int(scale.view(np.uint32)),
               "original": int(direct[i, j]), "alternate": int(other[i, j])}


def fingerprint(folder, stem, engine):
    if engine == "xla":
        hlo = (folder / f"{stem}.hlo").read_text()
        return {"divide": hlo.count(" divide("), "multiply": hlo.count(" multiply("),
                "f64": "f64[" in hlo, "sha256": sha256(hlo.encode()).hexdigest()}
    flow = (folder / f"{stem}.flow.mlir").read_text()
    return {"divide": flow.count("arith.divf "), "multiply": flow.count("arith.mulf "),
            "f64": " : f64" in flow, "sha256": sha256(flow.encode()).hexdigest()}


def execute(words, scale, peak, backend, folder, cache, records):
    """Reuse a dynamic executable only when its serialized program is identical."""
    for mode in MODES:
        data, args = lower_weights(mode, words, peak if mode == "ideal" else scale)
        label = sha256(data).hexdigest()
        for engine in engines(backend):
            flags = (False, True) if engine == "iree" and mode in ("ideal", "division64") else (False,)
            for keep in flags:
                name = f"{engine}_{mode}" + ("_keep_f64" if keep else "")
                key = name, label
                if key not in cache:
                    stem = f"{name}_{label[:16]}"
                    (folder / f"{stem}.mlir").write_bytes(data)
                    cache[key] = compile_cpu(data, engine, folder / stem, capture_flow=True, keep_f64=keep)
                    records[stem] = {"source_sha256": label, **fingerprint(folder, stem, engine)}
                (result,) = cache[key](*args)
                require(result.shape == (len(words), words.shape[2], words.shape[1]) and result.dtype == np.int8,
                        "wrong weight output type or orientation")
                yield name, result


def trial(source, stock, backend, root, reference=None):
    deployed = projections(stock)
    inverse = {k: np.argsort(p) for k, p in orders().items()}
    groups = defaultdict(list)
    for name in sorted(deployed):
        groups[deployed[name][0].shape].append(name)
    cache, records, batches = {}, {}, []
    matches = defaultdict(lambda: set(PROFILES))
    digests = defaultdict(sha256)
    counts = defaultdict(int)
    changes = {p: [] for p in PROFILES[1:]}
    folder = root / "compiler"
    folder.mkdir()
    with safe_open(source, framework="numpy") as f:
        require({n for n in f.keys() if n.endswith("_proj.weight")} == set(deployed),
                "BF16 projection names differ from ONNX")
        for (k, n), group in sorted(groups.items()):
            for start in range(0, len(group), 6):
                names = group[start:start + 6]
                words = np.stack([f.get_tensor(name) for name in names])
                require(words.dtype == ml_dtypes.bfloat16 and words.shape == (len(names), n, k),
                        "wrong BF16 source dimensions")
                peak = np.max(np.abs(words.astype(np.float32)), axis=(1, 2))
                scale = np.stack([deployed[name][1] for name in names])
                require(np.array_equal((peak.astype(np.float64) / 127).astype(np.float32), scale),
                        "stored scale disagrees with the source peak")
                gold = [expected(w, s, p) for w, s, p in zip(words, scale, peak, strict=True)]
                for i, name in enumerate(names):
                    direct = deployed[name][0]
                    require(np.array_equal(gold[i]["direct"], direct), "direct f32 division disagrees with export")
                    for profile in changes:
                        changes[profile].extend(locations(name, words[i], scale[i], peak[i], direct,
                                                          gold[i][profile], profile, inverse[k]))
                batches.append({"shape": words.shape, "names": names, "scale_bits": scale.view(np.uint32).tolist()})
                for path, matrix in execute(words, scale, peak, backend, folder, cache, records):
                    digests[path].update(matrix.tobytes())
                    for j, data in enumerate(matrix):
                        counts[path] += int(np.count_nonzero(data != deployed[names[j]][0]))
                        matches[path].intersection_update({p for p in matches[path] if np.array_equal(data, gold[j][p])})
                print(f"checked {len(batches)}/28 BF16 batches", flush=True)
    for profile, rows in changes.items():
        rows.sort(key=lambda r: (r["name"], r["input"], r["output"]))
        (root / f"{profile}.json").write_text(json.dumps(rows, indent=2) + "\n")
        if reference:
            given = json.loads((reference / f"{profile}.json").read_text())
            require(rows == sorted(given, key=lambda r: (r["name"], r["input"], r["output"])),
                    f"external coordinate mismatch for {profile}")
    require({k: len(v) for k, v in changes.items()} == {"reciprocal32": 102, "division64": 316, "ideal": 130},
            "changed reference differences")
    results = {}
    for name, options in matches.items():
        require(len(options) == 1, f"unexpected arithmetic policy for {name}: {options}")
        profile = next(iter(options))
        results[name] = {"different": counts[name], "profile": profile, "sha256": digests[name].hexdigest()}
    summary = {"source_revision": REVISION, "source_sha256": FILES[FILE][1],
               "onnx_revision": q.REVISION, "onnx_sha256": q.FILES[q.WEIGHTS][1],
               "matrices": len(deployed), "coefficients": sum(w.size for w, _ in deployed.values()),
               "executables": len(records), "coordinates_compared": bool(reference), "outputs": results}
    (root / "compile.json").write_text(json.dumps({"batches": batches, "compiler": records}, indent=2) + "\n")
    (root / "weights.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary, changes
