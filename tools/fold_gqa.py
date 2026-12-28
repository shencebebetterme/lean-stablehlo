#!/usr/bin/env python3
"""Incrementally update a GQA cache or remove a repeated operand from a dot.

Use --allow-live-prefix for initialized live prefixes and legal cursors only.
Dot certificates identify operand pairs. Use --allow-same-inputs explicitly to
emit dot MLIR, since XLA may choose a different floating-point reduction.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from check_mlir import ir, make_ir_context, require, stablehlo
import gqa_mlir
from proof_gate import replay


def shaped(value, shape, loc):
    return ir.RankedTensorType.get(shape, ir.RankedTensorType(value.type).element_type, loc=loc)


def cache(site, args, ops):
    raw, view, fresh, _ = args
    compact, broadcast, flat = gqa_mlir.cache_ops(ops)[1]
    loc, ip = broadcast.location, ir.InsertionPoint(broadcast)
    b, k, g, _, width, step = site.fields()
    chunk = stablehlo.BroadcastInDimOp(
        shaped(raw, [b, k, g, step, width], loc), fresh, [0, 1, 3, 4], loc=loc, ip=ip,
    ).result
    new_heads = stablehlo.ReshapeOp(
        shaped(view, [b, k * g, step, width], loc), chunk, loc=loc, ip=ip,
    ).result
    update = stablehlo.DynamicUpdateSliceOp(
        view, new_heads, list(compact.operands)[2:], loc=loc, ip=ip,
    ).result
    flat.result.replace_all_uses_with(update)
    flat.erase()
    broadcast.erase()


def dot(site, args, ops):
    x, y = args
    broadcast, flat, old = ops
    b, k, g, m, d, n = site.fields()
    loc, ip = old.location, ir.InsertionPoint(broadcast)
    lhs = stablehlo.ReshapeOp(shaped(x, [b, k, g, m, d], loc), x, loc=loc, ip=ip).result
    numbers = stablehlo.DotDimensionNumbers.get([0, 1], [0, 1], [4], [2])
    value = stablehlo.DotGeneralOp(
        shaped(x, [b, k, g, m, n], loc), lhs, y, numbers,
        precision_config=old.attributes["precision_config"], loc=loc, ip=ip,
    ).result
    result = stablehlo.ReshapeOp(old.result.type, value, loc=loc, ip=ip).result
    old.result.replace_all_uses_with(result)
    old.erase()
    flat.erase()
    broadcast.erase()


def propose(text):
    """Build an untrusted proposal. Only checked_candidate can approve output."""
    site, _ = gqa_mlir.extract(text)
    with make_ir_context():
        module, _, args, ops, _ = gqa_mlir.parse(text)
        rewrite = cache if site.family == "cache" else dot
        rewrite(site, args, ops)
        require(module.operation.verify(), "MLIR rejected the GQA proposal")
        return str(module)


def certificate(site, order, mismatch):
    if site.family == "cache":
        family = "Cache"
        statement, method = ("Different", "different") if mismatch else ("Correct", "correct")
        positive = "Correct"
    else:
        family = "Dot"
        statement, method = ("Mismatch", "mismatch") if mismatch else ("SameInputs", "same_inputs")
        positive = "SameInputs"
    # Only numeric literals and finite choices from the verified grammar.
    fields = ", ".join(map(str, site.fields()))
    proof = f"""import StableHLO.GQA{family}
open StableHLO.GQA

def rewrite : {family}Request := ⟨{fields}, .{order}⟩

theorem checked : rewrite.{statement} := rewrite.{method} (by decide +kernel)
"""
    if mismatch:
        proof += f"theorem rejected : ¬rewrite.{positive} := checked.refutes\n"
    return proof + "\n#print axioms checked\n", statement


def checked_candidate(before, candidate=None, *, cursor=None, allow_live_prefix=False, allow_same_inputs=False):
    after = propose(before) if candidate is None else candidate
    # Reconstruct the request from the exact texts, independent of the builder.
    site, _ = gqa_mlir.extract(before)
    _, order = gqa_mlir.extract(after, site)
    if cursor is not None:
        require(site.family == "cache", "--cursor is only supported for cache updates")
        cap, _, size = site.dimensions
        require(0 <= cursor <= cap - size, "cursor would be clamped, refusing the update")
    mismatch = order == "tiled" and site.groups > 1 and site.heads > 1
    proof, statement = certificate(site, order, mismatch)
    replay(proof, statement)
    report = {
        "kind": site.family, "layout": order, "dtype": site.dtype, "batch": site.batch,
        "kv_heads": site.heads, "group_size": site.groups, "theorem": statement,
        "kernel_replay": True, "before_sha256": hashlib.sha256(before.encode()).hexdigest(),
        "target_sha256": hashlib.sha256(after.encode()).hexdigest(),
    }
    if site.family == "cache":
        cap, width, step = site.dimensions
        report.update(capacity=cap, width=width, update=step, maximum_cursor=cap - step,
                      status="different" if mismatch else "live_prefix",
                      requires="valid compact and expanded prefixes with cursor equal to live length")
    else:
        rows, depth, cols = site.dimensions
        report.update(rows=rows, depth=depth, columns=cols,
                      status="operand_mismatch" if mismatch else "same_inputs",
                      requires="common numerical evaluator for equal outputs")
    if mismatch:
        report["witness"] = {"query_head": 1, "source_kv_head": 0, "target_kv_head": 1,
                             "other_coordinates": 0}
        # The Lean witness starts from empty storage, regardless of --cursor.
        if site.family == "cache":
            report["witness"]["initial_live_length"] = 0
        return 1, report, None, proof
    if site.family == "cache" and not allow_live_prefix:
        return 3, {**report, "release": "use --allow-live-prefix for the state invariant"}, None, proof
    if site.family == "dot" and not allow_same_inputs:
        return 3, {**report, "release": "use --allow-same-inputs for the weaker contract"}, None, proof
    return 0, report, after, proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--candidate", type=Path, help="check an externally generated target")
    parser.add_argument("--emit-lean", action="store_true")
    parser.add_argument("--cursor", type=int, help="also check a proposed live length against capacity")
    parser.add_argument("--allow-live-prefix", action="store_true", help="accept the cache state invariant")
    parser.add_argument("--allow-same-inputs", action="store_true", help="accept the dot operand contract")
    args = parser.parse_args()
    try:
        target = args.candidate.read_text() if args.candidate else None
        code, report, approved, proof = checked_candidate(
            args.input.read_text(), target, cursor=args.cursor,
            allow_live_prefix=args.allow_live_prefix or args.emit_lean,
            allow_same_inputs=args.allow_same_inputs or args.emit_lean,
        )
        print(json.dumps(report), file=sys.stderr)
        if args.emit_lean:
            sys.stdout.write(proof)
        elif code == 0:
            sys.stdout.write(approved)
        return code
    except (ValueError, OSError, ir.MLIRError, RecursionError, subprocess.SubprocessError) as error:
        print(json.dumps({"status": "invalid", "error": str(error)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
