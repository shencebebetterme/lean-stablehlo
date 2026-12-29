#!/usr/bin/env python3
"""Check an arithmetic deployment grid and replay every verdict with Lean."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
LAYOUT = ("block", "bias", "rows")
SOURCE = ("max_batch", "min_blocks", "max_blocks", *LAYOUT)
AXIS = ("first", "step", "steps")


def distinct(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON field")
    return obj


def fields(obj, keys):
    if type(obj) is not dict or set(obj) != set(keys):
        raise ValueError(f"expected fields {keys}")
    values = tuple(obj[k] for k in keys)
    if any(type(n) is not int or not 0 <= n < 2**31 for n in values):
        raise ValueError("expected nonnegative i32 parameters")
    return values


def value(axis, index):
    return axis[0] + axis[1] * index


def parse(request, mlir):
    data = json.loads(request.decode("utf-8"), object_pairs_hook=distinct)
    if type(data) is not dict or set(data) != {"source", "batch", "width", "target"}:
        raise ValueError("expected source, batch, width and target")
    source = fields(data["source"], SOURCE)
    target = fields(data["target"], LAYOUT)
    batch, width = (fields(data[k], AXIS) for k in ("batch", "width"))
    for axis in batch, width:
        if not axis[1] or value(axis, axis[2]) >= 2**31:
            raise ValueError("expected positive step and i32 endpoint")
    if not all((*source, *target)) or source[1] > source[2]:
        raise ValueError("expected positive export and target parameters and ordered bounds")
    if mlir is not None:
        from profile_export import read_export
        if read_export(mlir) != source:
            raise ValueError("source disagrees with JAX export")
    return source, batch, width, target


def violation(source, target, b, w):
    limit, lo, hi, c, _, _ = source
    block, bias, rows = target
    if not 1 <= b <= limit:
        return "batch_range", f"¬ (1 ≤ {b} ∧ {b} ≤ request.source.maxBatch)"
    if w % c:
        return "export_divisibility", f"¬ request.source.layout.block ∣ {w}"
    if not lo <= w // c <= hi:
        k = f"{w} / request.source.layout.block"
        return "block_range", f"¬ (request.source.minBlocks ≤ {k} ∧ {k} ≤ request.source.maxBlocks)"
    if w % block:
        return "reshape", f"¬ request.target.block ∣ {w}"
    if bias not in (1, block):
        return "broadcast", "¬ (request.target.bias = 1 ∨ request.target.bias = request.target.block)"
    if rows > w // block:
        return "slice", f"{w} / request.target.block < request.target.rows"
    if target != source[3:]:
        return "layout_changed", "request.target ≠ request.source.layout"


def record(values):
    return "⟨" + ", ".join(map(str, values)) + "⟩"


def certify(source, batch, width, target):
    exported = record((*source[:3], record(source[3:])))
    size = (batch[2] + 1) * (width[2] + 1)
    cert = ("import StableHLO.Profile\nopen StableHLO.Profile\n\n"
            f"def request : Request := ⟨{exported}, {record(batch)}, "
            f"{record(width)}, {record(target)}⟩\n\n"
            "theorem count : (request.batch.steps + 1) * (request.width.steps + 1) = "
            f"{size} := by decide +kernel\n")
    for i, j in [(0, 0), (0, min(1, width[2])), (batch[2], width[2])]:
        b, w = value(batch, i), value(width, j)
        failure = violation(source, target, b, w)
        if failure:
            reason, claim = failure
            cert += (f"theorem witness : request.Witness {i} {j} := by decide +kernel\n"
                     f"theorem shape : (request.batch.value {i}, request.width.value {j}) = "
                     f"({b}, {w}) := by decide +kernel\n"
                     f"theorem cause : {claim} := by decide +kernel\n"
                     "theorem checked : ¬ request.Preserves := Request.reject witness\n"
                     f"theorem failure : ¬ request.Runs {b} {w} :=\n"
                     "  fun h => witness.2.2 ((request.safe_iff_runs ..).mpr h)\n"
                     "theorem operational : ¬ request.Executes :=\n"
                     "  fun h => checked (request.iff_executes.mpr h)\n")
            return 1, dict(status="rejected", shapes=size, witness=[b, w], reason=reason), cert
    cert += ("theorem checked : request.Preserves :=\n"
             "  request.iff_probes.mpr (by decide +kernel)\n"
             "theorem operational : request.Executes := request.iff_executes.mp checked\n"
             "theorem reads : request.SameReads := Request.same_reads checked\n")
    return 0, dict(status="preserved", shapes=size), cert


def bound_certificate(request, mlir=None):
    """Hash and parse the same byte snapshots. Lean sees only validated naturals
    and the fixed template. The digest comments belong to the external verifier.
    """
    code, report, proof = certify(*parse(request, mlir))
    request_hash = sha256(request).hexdigest()
    mlir_hash = sha256(mlir).hexdigest() if mlir is not None else None
    header = (f"-- request-sha256 {request_hash}\n"
              f"-- mlir-sha256 {mlir_hash or 'unbound'}\n")
    report.update(request_sha256=request_hash, mlir_sha256=mlir_hash,
                  mlir_checked=mlir is not None)
    return code, report, (header + proof).encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("request", type=Path)
    parser.add_argument("--mlir", type=Path, help="bind source to a JAX StableHLO export")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--emit-lean", action="store_true", help="write the checked certificate")
    mode.add_argument("--verify-lean", type=Path, metavar="FILE",
                      help="compare FILE byte-for-byte, then replay only the regenerated proof")
    args = parser.parse_args()
    try:
        request = args.request.read_bytes()
        mlir = args.mlir.read_bytes() if args.mlir is not None else None
        code, report, cert = bound_certificate(request, mlir)
        if args.verify_lean is not None:
            if args.verify_lean.read_bytes() != cert:
                raise ValueError("certificate mismatch: check raw request, MLIR and proof bytes")
            report["certificate_verified"] = True
        result = subprocess.run(["lake", "env", "lean", "-DwarningAsError=true", "--stdin"],
                                input=cert, capture_output=True, cwd=ROOT)
        if result.returncode or result.stderr or result.stdout:
            log = (result.stdout + result.stderr).decode("utf-8", "replace")
            raise ValueError(f"Lean replay failed: {log}")
    except Exception as exc:
        print(f"check_profile: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    if args.emit_lean:
        sys.stdout.buffer.write(cert)
    else:
        print(json.dumps(report))
    return code


if __name__ == "__main__":
    sys.exit(main())
