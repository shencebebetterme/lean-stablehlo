"""Propose and replay a saturating pair projection or an output-only census."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import lax
import numpy as np

from attention_gate import digest
from check_mlir import make_ir_context, require
from gather_gate import archive, bind, literal, preserve_metadata, read_arrays
import gather_ir
import gather_pairs
import narrow_ir
from proof_gate import require_kernel
from replay_qkv import lower


def proposal(spec, layout):
    """Raw U8 × S8 partials, saturating i16 cast and zero-point correction."""
    require(layout in ("packed", "ordered") and spec.depth % 2 == 0, "expected a known layout and an even K")

    @jax.jit
    def project(x, z, w, sums):
        if layout == "ordered":
            x = lax.gather(
                x, jnp.asarray(spec.indices, jnp.int32)[:, None],
                lax.GatherDimensionNumbers(offset_dims=(0, 1), collapsed_slice_dims=(2,), start_index_map=(2,)),
                (*x.shape[:2], 1), mode="promise_in_bounds",
            )
        shape = (*spec.frame, spec.total, spec.depth // 2)

        def lane(i):
            # Slice before extending, so the backend need not materialize the entire i32 bank.
            u = lax.slice(x, (0, 0, i), x.shape, (1, 1, 2)).astype(jnp.int32)
            v = lax.slice(w, (0, i), w.shape, (1, 2)).astype(jnp.int32)
            return lax.mul(lax.broadcast_in_dim(u, shape, (0, 1, 3)), lax.broadcast_in_dim(v, shape, (2, 3)))

        raw = lax.add(lane(0), lane(1))
        sat = lax.clamp(jnp.int32(-32768), raw, jnp.int32(32767))
        word = lax.convert_element_type(sat, jnp.int16)
        total = lax.reduce(word.astype(jnp.int32), jnp.int32(0), lax.add, (3,))
        off = lax.mul(lax.broadcast_in_dim(z.astype(jnp.int32), sums.shape, ()), sums)
        y = lax.sub(total, lax.broadcast_in_dim(off, total.shape, (2,)))
        return tuple(lax.slice_in_dim(y, start, start + n, axis=2)
                     for start, n in zip(spec.starts, spec.widths, strict=True))

    s = jax.ShapeDtypeStruct
    return lower(project, s((*spec.frame, spec.depth), np.uint8), s((), np.uint8),
                 s((spec.total, spec.depth), np.int8), s((spec.total,), np.int32)).encode()


@jax.jit
def decode(y):
    """Signed remainder first. Multiplying the unreduced input by two can overflow i32."""
    def splat(i):
        return lax.broadcast_in_dim(jnp.int32(i), y.shape, ())

    rem = lax.rem(y, splat(255))
    decoded = lax.rem(lax.sub(splat(510), lax.mul(splat(2), rem)), splat(255))
    tiles = lax.slice(decoded, (0, 2, 0), decoded.shape)
    return lax.reduce(tiles, jnp.int32(0), lax.add, (1,))


def propose(plan, layout):
    with make_ir_context() as ctx:
        _, original, _ = gather_ir.read(plan.before, ctx)
        _, target, _ = narrow_ir.read(proposal(plan.spec, layout), ctx)
        preserve_metadata(original, target)
        require(target.operation.verify(), "invalid proposed pair lowering")
        return plan.spec.container.encode(target)


def certificate(plan, layout):
    if layout == "decoder":
        claim, method = "Counted", "counted"
    else:
        require(layout in ("ordered", "packed"), "unknown layout")
        claim, method = f"Lowered .{layout}", f"lowered .{layout}"
    proof = f"""import StableHLO.GatherCensus
open StableHLO.Gather

def rewrite : Request :=
  ⟨{literal(plan.request)}⟩

theorem checked : rewrite.{claim} :=
  rewrite.{method} (by decide +kernel)

#print axioms checked
"""
    require_kernel(proof, "checked")
    return proof


@dataclass(frozen=True)
class Program:
    """The projection theorem remains conditional on verification of the specific bank."""
    layout: str
    data: bytes
    proof: str

    @classmethod
    def check(cls, plan, layout, candidate=None):
        data = propose(plan, layout) if candidate is None else candidate
        observed = narrow_ir.inspect(data, plan.spec)
        require(observed == layout, "the artifact uses a different layout than the selected bank")
        return cls(observed, data, certificate(plan, observed))

    @classmethod
    def decoder(cls, plan, candidate=None):
        spec = plan.spec
        if candidate is None:
            arg = jax.ShapeDtypeStruct((*spec.frame, spec.total), np.int32)
            with make_ir_context() as ctx:
                _, module, _ = narrow_ir.read(lower(decode, arg).encode(), ctx)
                candidate = spec.container.encode(module)
        narrow_ir.inspect_decoder(candidate, spec)
        return cls("decoder", candidate, certificate(plan, "decoder"))


@dataclass
class Banks:
    """Two physical layouts, sharing one array of verified per-channel sums."""
    packed: np.ndarray
    ordered: np.ndarray
    sums: np.ndarray
    data: dict
    audits: dict

    @classmethod
    def check(cls, plan, weights):
        require(plan.spec.depth % 2 == 0, "the pair lowering requires an even K")
        checked = bind(plan, weights)
        require(checked.payload is not None, "packed bank or compensation check failed")
        packed, sums = read_arrays(checked.payload, ("bank", "sums"))
        ordered = np.concatenate(weights)
        audits = {layout: gather_pairs.audit(plan, bank, "raw")
                  for layout, bank in (("packed", packed), ("ordered", ordered))}
        return cls(packed, ordered, sums, checked.report, audits)

    def choose(self, policy):
        require(policy in ("auto", "ordered", "packed"), "unknown policy")
        candidates = ("packed", "ordered") if policy == "auto" else (policy,)
        return next((name for name in candidates if self.audits[name]["native_accepted"]), None)

    def parameters(self, layout):
        require(layout in ("ordered", "packed"), "unknown layout")
        return (self.packed if layout == "packed" else self.ordered), self.sums

    def release(self, layout, payload=None):
        require(self.choose(layout) == layout, "attempt to release an unsafe bank")
        bank, sums = self.parameters(layout)
        if payload is None:
            payload = archive(bank, sums)
        got = read_arrays(payload, ("bank", "sums"))
        for actual, expected in zip(got, (bank, sums), strict=True):
            require(actual.dtype == expected.dtype and actual.shape == expected.shape and
                    np.array_equal(actual, expected), "candidate bytes or row sums differ from the selected bank")
        return payload, {"bank_sha256": digest(bank.tobytes()), "sums_sha256": digest(sums.astype("<i4").tobytes()),
                         "npz_sha256": digest(payload)}
