#!/usr/bin/env python3
"""Propose a transpose fold into dot_general and gate output on a Lean proof.

Read an MLIR file. Print the transformed MLIR (or certificate) only on
acceptance. Diagnostics always go to stderr. The original file is untouched.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from check_mlir import (
    DotFunction, extract, ir, make_ir_context, require, stablehlo,
)
from proof_gate import checked_pair


def propose(text: str, side: str) -> str:
    """Construct an untrusted candidate. Type validity alone is insufficient."""
    fn = extract(text)
    require(isinstance(fn, DotFunction), "expected two input paths and a terminal dot_general")
    require(side in ("lhs", "rhs"), "expected lhs or rhs")
    path = fn.plan[side]["ops"]
    require(path and path[-1]["op"] == "transpose", f"{side} does not end in transpose")
    slot = 0 if side == "lhs" else 1

    with make_ir_context():
        mod = ir.Module.parse(text)
        block = list(mod.body.operations)[0].body.blocks[0]
        dot = list(block.operations)[-2]
        tr = dot.operands[slot].owner
        require(tr.name == "stablehlo.transpose", "unexpected producer")
        perm = list(tr.attributes["permutation"])
        dims = stablehlo.DotDimensionNumbers(dot.attributes["dot_dimension_numbers"])
        batch = [dims.lhs_batching_dimensions, dims.rhs_batching_dimensions]
        contracting = [dims.lhs_contracting_dimensions, dims.rhs_contracting_dimensions]
        batch[slot] = [perm[i] for i in batch[slot]]
        contracting[slot] = [perm[i] for i in contracting[slot]]
        dot.attributes["dot_dimension_numbers"] = stablehlo.DotDimensionNumbers.get(
            batch[0], batch[1], contracting[0], contracting[1],
        )
        dot.operands[slot] = tr.operands[0]
        tr.erase()
        require(mod.operation.verify(), "candidate failed MLIR verification")
        return str(mod)


def checked_candidate(before, side, limit):
    """Return exit code, diagnostic and optional approved MLIR and Lean text."""
    return checked_pair(before, propose(before, side), limit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--side", choices=["lhs", "rhs"], default="rhs")
    parser.add_argument("--emit-lean", action="store_true",
                        help="print the checked proof in place of the transformed MLIR")
    parser.add_argument("--limit", type=int, default=0, help="row-major scan limit per operand")
    args = parser.parse_args()
    try:
        code, report, after, proof = checked_candidate(args.input.read_text(), args.side, args.limit)
        print(json.dumps(report), file=sys.stderr)
        if code == 0:
            sys.stdout.write(proof if args.emit_lean else after)
        return code
    except (ValueError, OSError, ir.MLIRError, subprocess.SubprocessError) as error:
        print(json.dumps({"status": "invalid", "error": str(error)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
