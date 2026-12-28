"""Propose a packed projection, then check the serialized program and all data."""

from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path
import subprocess
import tempfile

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

from attention_gate import digest
from check_mlir import CHECKER, ROOT, make_ir_context, require
from gather_ir import Spec, inspect, read
from proof_gate import require_kernel
from replay_qkv import lower, project


def producer(indices):
    """The original JAX graph. Each argument weight is already [channels,K]."""
    @jax.jit
    def ordered(x, zero, *weights):
        gathered = lax.gather(
            x, jnp.asarray(indices, jnp.int32)[:, None],
            lax.GatherDimensionNumbers(offset_dims=(0, 1), collapsed_slice_dims=(2,), start_index_map=(2,)),
            (*x.shape[:2], 1), mode="promise_in_bounds",
        )
        recentered = (gathered.astype(jnp.int16) - 128).astype(jnp.int8)
        offset = 128 - zero.astype(jnp.int32)
        return tuple(project(recentered, w) + offset * w.sum(axis=1, dtype=jnp.int32) for w in weights)

    return ordered


def proposal(spec):
    """Untrusted candidate uses a single packed matrix plus precomputed sums."""
    @jax.jit
    def packed(x, zero, weight, sums):
        recentered = (x.astype(jnp.int16) - 128).astype(jnp.int8)
        y = project(recentered, weight) + (128 - zero.astype(jnp.int32)) * sums
        return tuple(lax.slice_in_dim(y, start, start + n, axis=2)
                     for start, n in zip(spec.starts, spec.widths, strict=True))

    shape = jax.ShapeDtypeStruct
    return lower(packed, shape((*spec.frame, spec.depth), np.uint8), shape((), np.uint8),
                 shape((spec.total, spec.depth), np.int8), shape((spec.total,), np.int32)).encode()


def preserve_metadata(original, target):
    for old, new in ((original.operation, target.operation),
                     (original.body.operations[0], target.body.operations[0])):
        for key in list(new.attributes):
            if key != "function_type":
                del new.attributes[key]
        for key in old.attributes:
            if key not in ("function_type", "arg_attrs"):
                new.attributes[key] = old.attributes[key]


def translate(before, spec):
    with make_ir_context() as ctx:
        _, original, _ = read(before, ctx)
        _, target, ops = read(proposal(spec), ctx)
        preserve_metadata(original, target)
        if spec.precision == "omitted":
            for op in ops:
                if op.operation.name == "stablehlo.dot_general" and "precision_config" in op.attributes:
                    del op.attributes["precision_config"]
        require(target.operation.verify(), "MLIR rejected the packed module")
        return spec.container.encode(target)


def swaps(indices):
    """Represent the observed table as swaps of positions, starting at identity."""
    values = list(range(len(indices)))
    where = values.copy()
    result = []
    for i, wanted in enumerate(indices):
        j = where[wanted]
        if i != j:
            where[values[i]], where[wanted] = j, i
            values[i], values[j] = values[j], values[i]
            result.append((i, j))
    require(tuple(values) == tuple(indices), "failed to encode gather permutation")
    return result


def literal(request):
    # Only decimal integers are inserted into Lean syntax.
    moves = request["swaps"]
    groups = [str(moves[start:start+64]) for start in range(0, len(moves), 64)]
    changes = "[" + ",\n    ".join(groups) + "].flatten"
    data = ", ".join([str(list(request["frame"])), str(request["depth"]),
                      str(list(request["widths"])), str(list(request["starts"])), changes])
    return data


def certificate(request, witness=None):
    data = literal(request)
    claim, method, arguments = "Correct", "correct", ""
    if witness:
        if witness["kind"] == "weight":
            claim, method = "Mismatch", "mismatch"
            arguments = f" {witness['source_k']}"
        else:
            claim, method = "WrongTotal", "wrong_total"
        arguments += f" ({witness['old']}) ({witness['new']})"
    machine = (f"theorem machine : rewrite.MachineMismatch{arguments} := checked.machine\n\n"
               if claim == "Mismatch" else "")
    if claim == "Correct":
        machine = ("theorem guarded (m : Lanes) : rewrite.Guarded m :=\n"
                   "  rewrite.guarded m checked.1\n\n")
    text = f"""import StableHLO.GatherPair
open StableHLO.Gather

def rewrite : Request :=
  ⟨{data}⟩

theorem checked : rewrite.{claim}{arguments} :=
  rewrite.{method}{arguments} (by decide +kernel)

{machine}#print axioms checked
"""
    require_kernel(text, "checked")
    return text


@dataclass(frozen=True)
class Plan:
    spec: Spec
    before: bytes
    after: bytes
    request: dict
    proof: str

    @classmethod
    def check(cls, before, candidate=None):
        if candidate is None:
            candidate = translate(before, inspect(before))
        # Begin again in a fresh context. Validate exactly the two artifacts.
        spec = inspect(before, candidate)
        request = {"frame": spec.frame, "depth": spec.depth, "widths": spec.widths, "starts": spec.starts,
                   "indices": spec.indices, "swaps": swaps(spec.indices)}
        return cls(spec, before, candidate, request, certificate(request))

    def report(self):
        s = self.spec
        return {"source_sha256": digest(self.before), "optimized_sha256": digest(self.after),
                "order_i64_sha256": digest(np.asarray(s.indices, "<i8").tobytes()),
                "container": s.container.kind, "portable_version": s.container.version,
                "frame": s.frame, "depth": s.depth, "widths": s.widths, "starts": s.starts,
                "precision": s.precision, "kernel_replay": True, "theorem": "Gather.Request.Correct"}

    def write(self, root):
        ext = self.spec.container.suffix
        (root / f"optimized.{ext}").write_bytes(self.after)
        (root / "plan.json").write_text(json.dumps(self.request) + "\n")
        (root / "certificate.lean").write_text(self.proof)


def pack(weights, indices):
    raw = np.concatenate(weights)
    bank = np.empty(raw.shape, np.int8)
    bank[:, list(indices)] = raw
    return bank, bank.sum(axis=1, dtype=np.int32)


def archive(bank, sums):
    buf = BytesIO()
    np.savez(buf, bank=bank, sums=sums)
    return buf.getvalue()


def read_arrays(data, names):
    with np.load(BytesIO(data), allow_pickle=False) as saved:
        require(sorted(saved.files) == sorted(names), f"expected NPZ keys {names}")
        return tuple(saved[key] for key in names)


def check_weights(spec, weights):
    require(len(weights) == len(spec.widths), "wrong weight count")
    for x, n in zip(weights, spec.widths, strict=True):
        require(x.dtype == np.int8 and x.shape == (n, spec.depth), "expected signed [N,K] bytes")


def native(request, source, packed, totals):
    require(CHECKER.is_file(), "run 'lake build' first")
    with tempfile.TemporaryDirectory() as directory:
        files = []
        for name, data in (("plan.json", json.dumps(request).encode()), ("source.bin", source),
                           ("bank.bin", packed), ("sums.i32", totals)):
            path = Path(directory) / name
            path.write_bytes(data)
            files.append(path)
        process = subprocess.run([CHECKER, "--pack-data", *files], cwd=ROOT, capture_output=True, timeout=120)
    require(process.returncode in (0, 1) and not process.stderr, "native Lean data check failed")
    result = json.loads(process.stdout)
    require(result == {"accepted": process.returncode == 0, "depth": request["depth"],
                       "rows": sum(request["widths"]), "bytes": len(packed)}, "unexpected validator response")
    return result["accepted"]


@dataclass(frozen=True)
class Binding:
    """Nonempty payload only on success. The proof on refusal describes a test input."""
    report: dict
    proof: str
    payload: bytes | None


def bind(plan, weights, payload=None):
    spec = plan.spec
    check_weights(spec, weights)
    if payload is None:
        payload = archive(*pack(weights, spec.indices))
    bank, sums = read_arrays(payload, ("bank", "sums"))
    require(bank.shape == (spec.total, spec.depth) and bank.dtype == np.int8
            and sums.shape == (spec.total,) and sums.dtype == np.int32, "wrong packed parameter ABI")
    rows = np.concatenate(weights)
    raw, packed, totals = rows.tobytes(), bank.tobytes(), sums.astype("<i4", copy=False).tobytes()
    accepted = native(plan.request, raw, packed, totals)
    evidence = {"source_weights_sha256": digest(raw), "bank_sha256": digest(packed), "sums_sha256": digest(totals),
                "packed_npz_sha256": digest(payload), "weight_bytes": len(raw), "native_accepted": accepted}

    # Cross-check against an independent vectorized inverse read, including sums.
    different = bank[:, list(spec.indices)] != rows
    wrong_sum = sums != bank.sum(axis=1, dtype=np.int64)
    require(accepted == (not different.any() and not wrong_sum.any()), "Lean and NumPy data checks disagree")
    if accepted:
        return Binding(evidence, plan.proof, payload)

    if different.any():
        row, i = map(int, np.unravel_index(different.argmax(), different.shape))
        raw_k = spec.indices[i]
        witness = {"kind": "weight", "source_k": i, "activation_k": raw_k, "zero": 128,
                   "old": int(rows[row, i]), "new": int(bank[row, raw_k])}
    else:
        row = int(wrong_sum.argmax())
        witness = {"kind": "sum", "zero": 127, "old": int(rows[row].sum()), "new": int(sums[row])}
    port = max(i for i, start in enumerate(spec.starts) if start <= row)
    witness.update(port=port, channel=row - spec.starts[port], packed_row=row)
    return Binding({**evidence, "witness": witness}, certificate(plan.request, witness), None)
