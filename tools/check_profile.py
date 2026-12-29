#!/usr/bin/env python3
"""Check an arithmetic deployment grid and replay every verdict with Lean."""

import argparse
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


def parse(path, mlir):
    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=distinct)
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
    if mlir:
        from profile_export import read_export
        if read_export(mlir) != source:
            raise ValueError("source disagrees with JAX export")
    return source, batch, width, target


def violation(source, target, b, w):
    limit, lo, hi, c, _, _ = source
    block, bias, rows = target
    if not 1 <= b <= limit:
        return "batch_range"
    if w % c:
        return "export_divisibility"
    if not lo <= w // c <= hi:
        return "block_range"
    if w % block:
        return "reshape"
    if bias not in (1, block):
        return "broadcast"
    if rows > w // block:
        return "slice"
    if target != source[3:]:
        return "layout_changed"


def record(values):
    return "⟨" + ", ".join(map(str, values)) + "⟩"


def certify(source, batch, width, target):
    exported = record((*source[:3], record(source[3:])))
    cert = ("import StableHLO.Profile\nopen StableHLO.Profile\n\n"
            f"def request : Request := ⟨{exported}, {record(batch)}, "
            f"{record(width)}, {record(target)}⟩\n\n")
    size = (batch[2] + 1) * (width[2] + 1)
    for i, j in [(0, 0), (0, min(1, width[2])), (batch[2], width[2])]:
        b, w = value(batch, i), value(width, j)
        reason = violation(source, target, b, w)
        if reason:
            cert += (f"theorem witness : request.Witness {i} {j} := by decide +kernel\n"
                     f"theorem shape : (request.batch.value {i}, request.width.value {j}) = "
                     f"({b}, {w}) := by decide +kernel\n"
                     "theorem checked : ¬ request.Preserves := Request.reject witness\n")
            return 1, dict(status="rejected", shapes=size, witness=[b, w], reason=reason), cert
    cert += ("theorem checked : request.Preserves :=\n"
             "  request.iff_probes.mpr (by decide +kernel)\n")
    return 0, dict(status="preserved", shapes=size), cert


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("--mlir", type=Path, help="bind source to a JAX StableHLO export")
    parser.add_argument("--emit-lean", action="store_true")
    args = parser.parse_args()
    try:
        code, report, cert = certify(*parse(args.request, args.mlir))
        result = subprocess.run(["lake", "env", "lean", "-DwarningAsError=true", "--stdin"],
                                input=cert, text=True, capture_output=True, cwd=ROOT)
        if result.returncode or result.stderr:
            raise ValueError(f"Lean replay failed: {result.stdout}{result.stderr}")
    except Exception as exc:
        print(f"check_profile: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    report["mlir_checked"] = bool(args.mlir)
    sys.stdout.write(cert if args.emit_lean else json.dumps(report) + "\n")
    return code


if __name__ == "__main__":
    sys.exit(main())
