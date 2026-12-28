#!/usr/bin/env python3
"""Eliminate a last-axis activation gather and pack affine byte projections.

WEIGHTS.npz supplies w0, w1, ... in [output channels, K] order. Each
candidate consists of an optimized StableHLO program and packed.npz.
The transformation assumes an exact signed i8 × i8 → i32 dot. It does not
authorize saturating partial sums. Compile only trusted input modules.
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
from attention_ir import Container
from check_mlir import ir, require
from gather_gate import Plan, bind, read_arrays
import gather_pairs


def reference(plan, x, zero, weights):
    """Independent centered i64 reference on the original dense indices."""
    centered = np.take(x, plan.spec.indices, axis=-1).astype(np.int64) - int(zero)
    result = tuple(centered @ w.astype(np.int64).T for w in weights)
    require(all(y.min() >= -(2**31) and y.max() < 2**31 for y in result), "out of i32 range")
    return tuple(y.astype(np.int32) for y in result)


def execute(plan, weights, payload, inputs, backend, root=None):
    x, zero = inputs
    require(x.shape == (*plan.spec.frame, plan.spec.depth) and x.dtype == np.uint8
            and zero.shape == () and zero.dtype == np.uint8, "expected u8 activation and scalar u8 zero")
    oracle = reference(plan, x, zero, weights)
    packed = read_arrays(payload, ("bank", "sums"))
    observations = {}
    ok = True
    for engine in engines(backend):
        item = {}
        for name, artifact, params in (("source", plan.before, weights), ("packed", plan.after, packed)):
            path = root / f"{engine}_{name}" if root else None
            results = compile_cpu(artifact, engine, path)(x, zero, *params)
            item[name] = [difference(a, b) for a, b in zip(oracle, results, strict=True)]
            ok = ok and all(not diff["changed"] for diff in item[name])
        observations[engine] = item
    return {"versions": versions(backend), "vs_i64": observations, "equal_bytes": ok,
            "inputs_sha256": [digest(a.tobytes()) for a in inputs]}


def release(root, plan, binding, weights, report, args):
    if args.inputs is not None:
        inputs = read_arrays(args.inputs.read_bytes(), ("activation", "zero"))
        checks = execute(plan, weights, binding.payload, inputs, args.backend or "xla", root)
        report["execution"] = checks
        if not checks["equal_bytes"]:
            return 4, {**report, "status": "runtime_difference"}
    if root:
        plan.write(root)
        (root / "packed.npz").write_bytes(binding.payload)
        (root / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return 0, report


def run(args):
    require(not args.backend or args.inputs, "--backend requires --inputs")
    require(not (args.emit_lean and args.inputs), "use --out or --check for execution")
    require(not args.out or not args.out.exists(), "choose a new --out directory")
    before = args.source.read_bytes()
    candidate = payload = None
    if args.candidate:
        ext = Container.detect(before).suffix
        candidate = (args.candidate / f"optimized.{ext}").read_bytes()
        payload = (args.candidate / "packed.npz").read_bytes()
    plan = Plan.check(before, candidate)
    params = args.weights.read_bytes()
    weights = read_arrays(params, tuple(f"w{i}" for i in range(len(plan.spec.widths))))
    binding = bind(plan, weights, payload)
    report = {**plan.report(), "source_npz_sha256": digest(params), "data": binding.report,
              "status": "exact_signed_dot"}
    if binding.payload is not None and args.pair_guard:
        bank, _ = read_arrays(binding.payload, ("bank", "sums"))
        audit = report["pair_guard"] = gather_pairs.audit(plan, bank, args.pair_guard)
        if not audit["native_accepted"]:
            proof = gather_pairs.counterexample(audit)
            if args.emit_lean:
                sys.stdout.write(proof)
            return 3, {**report, "status": "unsafe_pair", "theorem": "Gather.Lanes.witness"}
        report["theorem"] = "Gather.Request.Guarded"
    if args.emit_lean:
        sys.stdout.write(binding.proof)
    if binding.payload is None:
        name = {"weight": "Mismatch", "sum": "WrongTotal"}[binding.report["witness"]["kind"]]
        return 1, {**report, "status": "local_counterexample", "theorem": "Gather.Request." + name}
    if args.emit_lean:
        return 0, report
    if args.check:
        return release(None, plan, binding, weights, report, args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        root = Path(tmp) / "verified"
        root.mkdir()
        code, report = release(root, plan, binding, weights, report, args)
        if code == 0:
            root.rename(args.out)
        return code, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="StableHLO text, MLIR bytecode or JAX portable artifact")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, help="verify a directory containing the target and parameters")
    dest = parser.add_mutually_exclusive_group(required=True)
    dest.add_argument("--out", type=Path, help="write a new checked artifact directory")
    dest.add_argument("--check", action="store_true")
    dest.add_argument("--emit-lean", action="store_true")
    parser.add_argument("--pair-guard", choices=("raw", "centered"),
                        help="also require every adjacent pair in the packed bank to fit i16 for all inputs")
    parser.add_argument("--inputs", type=Path, help="run on an NPZ containing activation and zero")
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
