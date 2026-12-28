#!/usr/bin/env python3
"""Lower affine byte projections to explicit saturating i16 pairs, only on a checked bank.

Auto first tries eliminating the activation Gather. If that would allow
clipping, it checks a fused matrix with the original Gather and original
coefficient order. Refuse if neither layout is safe for every U8 input.
Use trusted MLIR only. Pair arithmetic is explicit in the output graph.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import BadZipFile

import numpy as np

from attention_cpu import compile_cpu, difference, engines, versions
from attention_gate import digest
from check_mlir import ir, require
from fuse_gather import reference
from gather_gate import Plan, read_arrays
from gather_pairs import counterexample
from narrow_gate import Banks, Program


def execute(plan, weights, program, payload, inputs, backend, root):
    x, z = inputs
    require(x.shape == (*plan.spec.frame, plan.spec.depth) and x.dtype == np.uint8
            and z.shape == () and z.dtype == np.uint8, "expected u8 activation and scalar u8 zero")
    oracle = reference(plan, x, z, weights)
    params = read_arrays(payload, ("bank", "sums"))
    runs = {}
    ok = True
    for engine in engines(backend):
        runs[engine] = {}
        for name, data, arrays in (("source", plan.before, weights), ("lowered", program.data, params)):
            artifact = root / f"{engine}_{name}" if root else None
            result = compile_cpu(data, engine, artifact)(x, z, *arrays)
            checks = [difference(a, b) for a, b in zip(oracle, result, strict=True)]
            runs[engine][name] = checks
            ok = ok and all(d["changed"] == 0 for d in checks)
    return {"vs_i64": runs, "versions": versions(backend), "equal_bytes": ok,
            "inputs_sha256": [digest(a.tobytes()) for a in inputs]}


def run(args):
    require(not args.out or not args.out.exists(), "choose a new --out directory")
    require(not args.backend or args.inputs, "--backend requires --inputs")
    require(not (args.emit_lean and args.inputs), "use --check or --out for execution")
    plan = Plan.check(args.source.read_bytes())
    params = args.weights.read_bytes()
    weights = read_arrays(params, tuple(f"w{i}" for i in range(len(plan.spec.widths))))
    banks = Banks.check(plan, weights)
    layout = banks.choose(args.policy)
    report = {"wide": plan.report(), "source_npz_sha256": digest(params), "verification": banks.data,
              "audits": banks.audits, "policy": args.policy, "selected": layout}
    if layout is None:
        denied = ("packed", "ordered") if args.policy == "auto" else (args.policy,)
        proofs = {name: counterexample(banks.audits[name]) for name in denied}
        if args.emit_lean:
            sys.stdout.write(proofs[denied[0]])
        return 3, {**report, "status": "unsafe_pair", "rejected": denied, "theorem": "Gather.Lanes.witness"}
    filename = f"lowered.{plan.spec.container.suffix}"
    candidate = payload = None
    if args.candidate:
        candidate = (args.candidate / filename).read_bytes()
        payload = (args.candidate / "parameters.npz").read_bytes()
    program = Program.check(plan, layout, candidate)
    payload, digests = banks.release(layout, payload)
    report.update(status="safe_pairs", theorem=f"Gather.Request.Lowered .{layout}", kernel_replay=True,
                  parameters=digests, lowered_sha256=digest(program.data))
    if args.emit_lean:
        sys.stdout.write(program.proof)
        return 0, report
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent if args.out else None) as tmp:
        root = Path(tmp) / "verified" if args.out else None
        if root:
            root.mkdir()
        if args.inputs:
            arrays = read_arrays(args.inputs.read_bytes(), ("activation", "zero"))
            check = execute(plan, weights, program, payload, arrays, args.backend or "xla", root)
            report["execution"] = check
            if not check["equal_bytes"]:
                return 4, {**report, "status": "runtime_difference"}
        if root:
            (root / filename).write_bytes(program.data)
            (root / "parameters.npz").write_bytes(payload)
            (root / "plan.json").write_text(json.dumps(plan.request) + "\n")
            (root / "certificate.lean").write_text(program.proof)
            (root / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            root.rename(args.out)
        return 0, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="StableHLO text, MLIR bytecode or JAX portable artifact")
    parser.add_argument("--weights", type=Path, required=True, help="NPZ with i8 w0, w1, ... in [N,K] order")
    parser.add_argument("--policy", choices=("auto", "ordered", "packed"), default="auto")
    parser.add_argument("--candidate", type=Path, help="verify lowered artifact and parameters.npz together")
    dest = parser.add_mutually_exclusive_group(required=True)
    dest.add_argument("--out", type=Path, help="release to a new directory")
    dest.add_argument("--check", action="store_true")
    dest.add_argument("--emit-lean", action="store_true", help="on refusal show the first pair witness")
    parser.add_argument("--inputs", type=Path, help="NPZ with u8 activation and scalar u8 zero")
    parser.add_argument("--backend", choices=("xla", "iree", "both"), help="CPU backend, defaults to XLA")
    try:
        code, report = run(parser.parse_args())
        print(json.dumps(report, allow_nan=False), file=sys.stderr)
        return code
    except (ValueError, OSError, RuntimeError, KeyError, TypeError, ir.MLIRError, IndexError, OverflowError,
            EOFError, BadZipFile, subprocess.SubprocessError) as error:
        print(json.dumps({"status": "invalid", "error": str(error)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
