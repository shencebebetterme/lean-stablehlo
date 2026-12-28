#!/usr/bin/env python3
"""Fuse broadcasts and adjacent transposes in static StableHLO layout paths.

Read one verified module. Emit transformed MLIR or its Lean certificate on
stdout only after kernel replay succeeds. Diagnostics go to stderr.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from check_mlir import DotFunction, extract, ir, make_ir_context, require, stablehlo
from proof_gate import checked_pair


def axis_map(op):
    """Return the destination axis for each input axis, in input order."""
    src = ir.RankedTensorType(op.operands[0].type).rank
    dst = ir.RankedTensorType(op.results[0].type).rank
    if op.name == "stablehlo.broadcast_in_dim":
        dims = list(op.attributes["broadcast_dimensions"])
        require(len(dims) == src == len(set(dims)) and all(0 <= k < dst for k in dims),
                "invalid broadcast_dimensions")
        return dims
    require(op.name == "stablehlo.transpose", "unexpected axis operation")
    perm = list(op.attributes["permutation"])
    require(src == dst == len(perm) and set(perm) == set(range(src)),
            "invalid transpose permutation")
    # StableHLO transpose gives the input axis for each *output* axis.
    inverse = [0] * src
    for result, operand in enumerate(perm):
        inverse[operand] = result
    return inverse


def replace_run(run):
    """Replace a maximal run in dataflow order. Only touch runs with a broadcast."""
    if len(run) < 2 or not any(op.name == "stablehlo.broadcast_in_dim" for op in run):
        return False
    axes = axis_map(run[0])
    for op in run[1:]:
        dest = axis_map(op)
        axes = [dest[i] for i in axes]
    last = run[-1]
    fused = stablehlo.BroadcastInDimOp(
        last.results[0].type, run[0].operands[0], axes,
        loc=last.location, ip=ir.InsertionPoint(last),
    )
    last.results[0].replace_all_uses_with(fused.result)
    for op in reversed(run):
        op.erase()
    return True


def propose(text: str) -> str:
    """Construct an untrusted candidate from unary or terminal-dot layout paths."""
    fn = extract(text)  # Verify the supported fragment and linear uses before mutation.
    with make_ir_context():
        mod = ir.Module.parse(text)
        block = list(mod.body.operations)[0].body.blocks[0]
        ops = list(block.operations)
        sink = ops[-2] if isinstance(fn, DotFunction) else ops[-1]
        changed = False
        # Walk the two sides of a dot separately, even when their operations
        # are interleaved in the block. Never move axes through a reshape.
        for arg, value in zip(block.arguments, list(sink.operands), strict=True):
            run = []
            while value != arg:
                op = value.owner
                value = op.operands[0]
                if op.name == "stablehlo.reshape":
                    changed |= replace_run(run[::-1])
                    run.clear()
                else:
                    run.append(op)
            changed |= replace_run(run[::-1])
        require(changed, "no adjacent broadcast and axis operation to fuse")
        require(mod.operation.verify(), "candidate failed MLIR verification")
        return str(mod)


def checked_candidate(before: str, limit: int = 0):
    return checked_pair(before, propose(before), limit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--emit-lean", action="store_true",
                        help="print the checked proof in place of the transformed MLIR")
    parser.add_argument("--limit", type=int, default=0, help="row-major scan limit per path")
    args = parser.parse_args()
    try:
        code, report, after, proof = checked_candidate(args.input.read_text(), args.limit)
        print(json.dumps(report), file=sys.stderr)
        if code == 0:
            sys.stdout.write(proof if args.emit_lean else after)
        return code
    except (ValueError, OSError, ir.MLIRError, subprocess.SubprocessError) as error:
        print(json.dumps({"status": "invalid", "error": str(error)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
