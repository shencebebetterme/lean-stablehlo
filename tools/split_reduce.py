#!/usr/bin/env python3
"""Split leading-axis concatenate/reduce into local reductions and a merge tree.

Print the transformed module or its Lean theorem only after kernel replay.
Optionally supply a separately generated target with --candidate.
"""

import argparse
import json
from math import prod
from pathlib import Path
import subprocess
import sys

from check_mlir import ir, make_ir_context, require, stablehlo
from proof_gate import replay
import reduce_mlir


def propose(text: str) -> str:
    """Clone the validated reduction region, widening locally when necessary."""
    src = reduce_mlir.source(text)
    with make_ir_context():
        mod, args, body, _ = reduce_mlir.parse(text)
        ops = {op.operation.name: op for op in body}
        red = ops["stablehlo.reduce"]
        cvt = ops.get("stablehlo.convert")
        ip = ir.InsertionPoint(red)
        layer = []
        for arg in args:
            if cvt is not None:
                shape = ir.RankedTensorType(arg.type).shape
                i32 = ir.IntegerType.get_signless(32)
                widened = ir.RankedTensorType.get(shape, i32, loc=cvt.location)
                arg = stablehlo.ConvertOp(widened, arg, loc=cvt.location, ip=ip).result
            local = red.operation.clone(ip=ip)
            local.operands[0] = arg
            layer.append(local.results[0])
        # Pair adjacent partials while retaining the source shard order.
        while len(layer) > 1:
            pairs = [ir.Operation.create(
                src.kind.operation, operands=layer[i:i+2], results=[red.results[0].type],
                loc=red.location, ip=ip,
            ).results[0] for i in range(0, len(layer) - 1, 2)]
            if len(layer) % 2:
                pairs.append(layer[-1])
            layer = pairs
        red.results[0].replace_all_uses_with(layer[0])
        red.erase()
        if cvt is not None:
            cvt.erase()
        ops["stablehlo.concatenate"].erase()
        require(mod.operation.verify(), "MLIR rejected the proposed shard reduction")
        return str(mod)


def plan_text(tree):
    if isinstance(tree, int):
        return f"(.arg {tree})"
    return f"(.merge {plan_text(tree[0])} {plan_text(tree[1])})"


def depth(tree):
    return 0 if isinstance(tree, int) else 1 + max(depth(tree[0]), depth(tree[1]))


def certificate(src: reduce_mlir.Source, tree) -> str:
    # Only numeric data and constructors from the finite profile table enter Lean.
    return f"""import StableHLO
open StableHLO.Reduction

def rewrite : Request where
  kind := .{src.kind.name}
  rows := {src.rows}
  inputs := {src.inputs}
  joined := {src.joined}
  output := {src.output}
  axis := {src.axis}
  dimensions := {src.dimensions}
  initial := {src.initial}
  target := {plan_text(tree)}

theorem checked : rewrite.Correct := rewrite.correct (by decide +kernel)

#print axioms checked
"""


def checked_candidate(before: str, candidate: str | None = None):
    after = propose(before) if candidate is None else candidate
    # Parse the exact strings to be certified, independently of graph mutation.
    src = reduce_mlir.source(before)
    tree = reduce_mlir.target(after, src)
    proof = certificate(src, tree)
    replay(proof, "Correct")
    report = {
        "status": "equivalent", "kernel_replay": True, "kind": src.kind.name,
        "rows": src.rows, "output_shape": src.output,
        "concatenated_elements": prod(src.joined),
        "partial_elements": len(src.inputs) * prod(src.output),
        "merge_tree": tree, "merge_depth": depth(tree),
    }
    return report, after, proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--candidate", type=Path, help="check this target instead of generating one")
    parser.add_argument("--emit-lean", action="store_true", help="emit the checked Lean theorem")
    args = parser.parse_args()
    try:
        candidate = args.candidate.read_text() if args.candidate else None
        report, after, proof = checked_candidate(args.input.read_text(), candidate)
        print(json.dumps(report), file=sys.stderr)
        sys.stdout.write(proof if args.emit_lean else after)
        return 0
    except (ValueError, OSError, ir.MLIRError, RecursionError, subprocess.SubprocessError) as error:
        print(json.dumps({"status": "invalid", "error": str(error)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
