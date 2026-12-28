#!/usr/bin/env python3
"""Pack three signed-byte StableHLO projections after replaying a Lean theorem.

Use --function qkv to transform a private callee in a larger JAX module.
With --candidate, check an external target instead of constructing one.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from check_mlir import ir, make_ir_context, require, stablehlo
from proof_gate import replay
import qkv_mlir


def propose(text, function="main"):
    """Generate a proposal. The output is untrusted until checked_candidate succeeds."""
    src = qkv_mlir.source(text, function)
    with make_ir_context():
        module, _, args, dots, _ = qkv_mlir.select(text, function)
        first = dots[0]
        loc, ip = first.location, ir.InsertionPoint(first)
        packed = stablehlo.ConcatenateOp(args[1:], 0, loc=loc, ip=ip).result
        result = ir.RankedTensorType.get([*src.frame, sum(src.widths)],
                                         ir.IntegerType.get_signless(32), loc=loc)
        dot = stablehlo.DotGeneralOp(
            result, args[0], packed, first.attributes["dot_dimension_numbers"],
            precision_config=first.attributes["precision_config"], loc=loc, ip=ip,
        ).result
        for op, start, width in zip(dots, src.starts, src.widths, strict=True):
            part = stablehlo.SliceOp(
                dot, [0] * len(src.frame) + [start], [*src.frame, start + width],
                [1] * (len(src.frame) + 1), loc=loc, ip=ip,
            ).result
            op.result.replace_all_uses_with(part)
        for op in dots:
            op.erase()
        require(module.operation.verify(), "MLIR verifier rejected the proposal")
        return str(module)


def certificate(site, starts, mismatch):
    # Lean input contains only integers and closed choices from the grammar.
    def triple(values):
        return "⟨" + ", ".join(map(str, values)) + "⟩"

    if mismatch is not None:
        port = qkv_mlir.PORTS[mismatch]
        statement, method = f"Different .{port}", f"different .{port}"
    elif site.depth <= 65535:
        statement, method = "CorrectAffine", "correct_affine"
    else:
        statement, method = "Correct", "correct"
    proof = f"""import StableHLO.QKVContext
open StableHLO.QKV

def rewrite : Request :=
  ⟨{list(site.frame)}, {site.depth}, {triple(site.widths)}, {triple(starts)}⟩

theorem checked : rewrite.{statement} := rewrite.{method} (by decide +kernel)
"""
    if mismatch is not None:
        proof += "theorem rejected : ¬rewrite.Correct := checked.refutes\n"
    elif statement == "CorrectAffine":
        proof += """
theorem preserved {β : Type} (context : rewrite.Kernel → β) {f : rewrite.Kernel}
    (fits : rewrite.Realizes f) : context f = context rewrite.reference :=
  checked.in_context context fits
"""
    return proof + "\n#print axioms checked\n", statement


def checked_candidate(before, candidate=None, function="main"):
    after = propose(before, function) if candidate is None else candidate
    # Always reparse BOTH exact texts after construction. No assumption about
    # the builder's slice offsets, proposed operand order or context is reused.
    site = qkv_mlir.source(before, function)
    starts = qkv_mlir.target(after, function, site)
    mismatch = next((i for i in range(3) if starts[i] != site.starts[i]), None)
    proof, theorem = certificate(site, starts, mismatch)
    replay(proof, theorem)
    report = {
        "status": "equivalent" if mismatch is None else "different",
        "function": function, "sites": site.calls, "theorem": theorem, "kernel_replay": True,
        "input": [*site.frame, site.depth], "widths": site.widths, "starts": starts,
        "before_sha256": hashlib.sha256(before.encode()).hexdigest(),
        "target_sha256": hashlib.sha256(after.encode()).hexdigest(),
    }
    if mismatch is not None:
        report["witness"] = {
            "port": qkv_mlir.PORTS[mismatch], "output_index": [0] * (len(site.frame) + 1),
            "activation_one": [0] * (len(site.frame) + 1), "weight_one": [0, 0],
            "all_other_entries": 0, "source_value": 1, "target_value": 0,
        }
        return 1, report, None, proof
    return 0, report, after, proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--function", default="main", help="name without the leading @")
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--emit-lean", action="store_true", help="emit a proof, also on a mismatch")
    args = parser.parse_args()
    try:
        target = args.candidate.read_text() if args.candidate else None
        code, report, after, proof = checked_candidate(args.input.read_text(), target, args.function)
        print(json.dumps(report), file=sys.stderr)
        if args.emit_lean:
            sys.stdout.write(proof)
        elif code == 0:
            sys.stdout.write(after)
        return code
    except (ValueError, OSError, ir.MLIRError, RecursionError, subprocess.SubprocessError) as error:
        print(json.dumps({"status": "invalid", "error": str(error)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
