"""Propose and independently validate one or two staged attention rewrites."""

from dataclasses import dataclass
import hashlib

from attention_ir import context, parse, same_context
from attention_match import discover, targets
from check_mlir import ir, make_ir_context, require, stablehlo
from fold_gqa import shaped
from proof_gate import require_kernel


def digest(data):
    return hashlib.sha256(data).hexdigest()


def build(window, tiled=False):
    """Untrusted MLIR builder. Tiling is only for the local negative control."""
    spec = window.spec
    first = window.ops[0]
    at = {"loc": first.location, "ip": ir.InsertionPoint(first)}
    out = window.ops[-1].result

    def tensor(shape):
        return shaped(out, shape, first.location)

    if spec.rule == "hoist":
        b, k, g, m, n = spec.dimensions
        pair = [g, k] if tiled else [k, g]
        compact = stablehlo.TransposeOp(window.inputs[0], [0, 1, 3, 2], **at).result
        value = stablehlo.BroadcastInDimOp(
            tensor([b, *pair, n, m]), compact, [0, 2 if tiled else 1, 3, 4], **at,
        ).result
    else:
        b, k, g, m, d, n = spec.dimensions
        x, y = window.inputs
        pair = [g, k] if tiled else [k, g]
        left = stablehlo.ReshapeOp(tensor([b, *pair, m, d]), x, **at).result
        if tiled:
            left = stablehlo.TransposeOp(left, [0, 2, 1, 3, 4], **at).result
        original = window.ops[2 if spec.rule == "dot" else 3]
        numbers = stablehlo.DotDimensionNumbers.get([0, 1], [0, 1], [4], [2])
        attrs = original.attributes
        precision = attrs["precision_config"] if "precision_config" in attrs else None
        value = stablehlo.DotGeneralOp(
            tensor([b, k, g, m, n]), left, y, numbers, precision_config=precision, **at,
        ).result
        if tiled:
            value = stablehlo.TransposeOp(value, [0, 2, 1, 3, 4], **at).result
    result = stablehlo.ReshapeOp(out.type, value, **at).result
    out.replace_all_uses_with(result)
    for op in reversed(window.ops):
        op.erase()


def propose(data, stage, *, tiled=False):
    """Return unapproved serialized bytes or None if there were no sites."""
    with make_ir_context() as ctx:
        container, module, ops = parse(data, ctx)
        windows = discover(ops, stage)
        if not windows:
            return None
        for window in reversed(windows):
            build(window, tiled)
        require(module.operation.verify(), "MLIR rejected the proposal")
        return container.encode(module)


def inspect(before, after, stage):
    """No locations, plan parameters or SSA objects from the builder are trusted."""
    with make_ir_context() as ctx:
        source, original, old = parse(before, ctx)
        target, candidate, new = parse(after, ctx)
        require(source == target, "container kind or portable target version changed")
        matched = discover(old, stage)
        require(matched, f"no supported {stage} sites")
        verified = targets(new, matched)
        left, right = context(original, matched), context(candidate, verified)
        same_context(original, candidate)
        require(left == right, "context, boundary operands or result wiring changed")
        sites = []
        for a, b in zip(matched, verified, strict=True):
            spec = b.spec
            sites.append({"rule": spec.rule, "dimensions": spec.dimensions, "layout": b.layout,
                          "dtype": spec.dtype, "precision": spec.precision,
                          "before_start": a.start, "after_start": b.start})
        return {"pass": stage, "before_sha256": digest(before), "after_sha256": digest(after),
                "context_sha256": digest(left), "sites": sites}


def site_proof(index, site):
    """Only print numeric literals and finite choices admitted by the reader."""
    rule, layout = site["rule"], site["layout"]
    dims = site["dimensions"]
    bad = layout == "tiled" and dims[1] > 1 and dims[2] > 1
    kind, accepted, method = {
        "hoist": ("HoistRequest", "Correct", "correct"),
        "dot": ("DotRequest", "SameInputs", "same_inputs"),
        "matmul": ("DotRequest", "SingleInputs", "single_inputs"),
    }[rule]
    statement = accepted
    if bad:
        statement, method = ("Different", "different") if rule == "hoist" else ("Mismatch", "mismatch")
        site["witness"] = {"query_head": 1, "old_kv_head": 0, "new_kv_head": 1}
    site["theorem"] = statement
    ns = f"Region{index}"
    values = ", ".join(map(str, dims))
    lines = [f"namespace {ns}", f"def rewrite : {kind} := ⟨{values}, .{layout}⟩",
             f"theorem checked : rewrite.{statement} := rewrite.{method} (by decide +kernel)"]
    if bad:
        why = "refutes_single" if rule == "matmul" else "refutes"
        lines.append(f"theorem rejected : ¬rewrite.{accepted} := checked.{why}")
    if rule == "hoist" and not bad:
        lines.extend(["theorem preserved {α β : Type} (x : rewrite.Input α) (next : rewrite.Output α → β) :",
                      "    next (rewrite.before x) = next (rewrite.after x) := checked.in_context x next"])
    lines.append(f"end {ns}")
    return "\n".join(lines), f"{ns}.rewrite.{statement}", f"{ns}.checked"


def certificate(sites):
    parts, claims, names = zip(*(site_proof(i, site) for i, site in enumerate(sites)), strict=True)
    term = names[-1]
    for name in reversed(names[:-1]):
        term = f"⟨{name}, {term}⟩"
    return "\n\n".join(["import StableHLO.GQAInline\nopen StableHLO.GQA", *parts,
                          f"theorem checked : {' ∧ '.join(claims)} := {term}", "#print axioms checked\n"])


@dataclass
class Validation:
    code: int
    report: dict
    proof: str
    output: bytes | None = None
    intermediate: bytes | None = None


def validate(before, mode="hoist", *, candidate=None, allow_same_inputs=False):
    """Validate all stages on the bytes just emitted. Release only after Lean replay."""
    require(mode in ("hoist", "grouped"), "unknown rewrite mode")
    with make_ir_context() as ctx:
        container, _, _ = parse(before, ctx)
    current = before
    stages = []
    intermediate = None
    for stage in (["hoist"] if mode == "hoist" else ["hoist", "group"]):
        terminal = stage == ("hoist" if mode == "hoist" else "group")
        after = candidate if terminal and candidate is not None else propose(current, stage)
        if after is None:
            require(not terminal, f"no supported {stage} sites")
            continue
        stages.append(inspect(current, after, stage))
        current = after
        if not terminal:
            intermediate = current
    sites = [site for stage in stages for site in stage["sites"]]
    proof = certificate(sites)
    require_kernel(proof, "checked")
    report = {"mode": mode, "container": container.kind, "portable_version": container.version,
              "before_sha256": digest(before), "target_sha256": digest(current),
              "kernel_replay": True, "stages": stages}
    if any("witness" in site for site in sites):
        return Validation(1, {**report, "status": "local_counterexample"}, proof)
    if mode == "grouped" and not allow_same_inputs:
        return Validation(3, {**report, "status": "withheld", "required": "--allow-same-inputs"}, proof)
    report["status"] = "equal_site_values" if mode == "hoist" else "same_dot_inputs"
    return Validation(0, report, proof, current, intermediate)
