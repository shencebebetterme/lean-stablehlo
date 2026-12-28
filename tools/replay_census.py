#!/usr/bin/env python3
"""Measure saturation by compiling both physical layouts and a weight-free decoder.

With no source, use a case where 255 clips cancel on the all-255 row.
For a custom graph, supply both --source and --weights. Only the static
K permutation, widths and weight bytes are reused in the fresh probe graph.
This diagnostic exercises refused layouts. Use lower_pairs.py to release code.
"""

import argparse
import json
from pathlib import Path
import tempfile

import jax
from jax import export
import numpy as np

from attention_cpu import versions
from attention_gate import digest
from check_mlir import require
from gather_gate import Plan, producer, read_arrays
from narrow_gate import Banks
from pair_census import Programs, measure, probes


def fixture():
    """255 unsafe packed pairs, yet the all-255 row is exactly zero."""
    values = [64, 65] * 127 + [-64, -65] * 128 + [0, 0]
    p = tuple(j for i in range(254) for j in (i, i + 254)) + (508, 510, 509, 511)
    row = np.array(values, np.int8)
    other = row.copy()
    other[508:510] = 0
    bank = np.stack((row, other, np.zeros_like(row)))
    ordered = bank[:, list(p)].copy()
    return p, (ordered[:2], ordered[2:])


def specialize(indices, weights):
    x, z = probes(len(indices))
    args = [jax.ShapeDtypeStruct(v.shape, v.dtype) for v in (x, z, *weights)]
    data = export.export(producer(indices))(*args).mlir_module_serialized
    plan = Plan.check(data)
    require((plan.spec.frame, plan.spec.indices, plan.spec.widths) ==
            (x.shape[:2], indices, tuple(len(w) for w in weights)), "different probe specialization")
    return plan


def experiment(root, args):
    example = not args.source
    if example:
        indices, weights = fixture()
    else:
        original = Plan.check(args.source.read_bytes())
        indices = original.spec.indices
        keys = tuple(f"w{i}" for i in range(len(original.spec.widths)))
        weights = read_arrays(args.weights.read_bytes(), keys)
        require(tuple(w.shape for w in weights) ==
                tuple((n, original.spec.depth) for n in original.spec.widths), "unexpected source matrix shapes")
    plan = specialize(indices, weights)
    banks = Banks.check(plan, weights)
    programs = Programs.build(plan, args.backend, root / "diagnostic")
    runs, _ = measure(programs, weights, banks)
    if example:
        np.savez(root / "weights.npz", **{f"w{i}": w for i, w in enumerate(weights)})
        x, z = probes(len(indices))
        np.savez(root / "inputs.npz", activation=x, zero=z)
    report = {"versions": versions(args.backend), "programs": programs.report, "data": banks.data,
              "audits": banks.audits, "selected": banks.choose("auto"), "engines": {}}
    if not example:
        report["source"] = original.report()
    for name, run in runs.items():
        packed = run["matrices"]["packed"]
        counts = run["observed"]["packed"]
        summary = {key: digest(y.tobytes()) for key, y in run["matrices"].items()}
        report["engines"][name] = {"outputs_sha256": summary, "packed_clips": int(counts.sum()),
                                   "cancelled_columns": int(np.count_nonzero((packed[:, 1] == 0) & (counts != 0)))}
        np.savez(root / f"{name}.npz", **run["matrices"], **{f"counts_{k}": v for k, v in run["observed"].items()})
        if example:
            column = packed[0, :, 0].tolist()
            require(column == [32895, 0, 32768, 127] and counts.tolist() == [[255, 254, 0]]
                    and banks.choose("auto") == "ordered", "cancellation witness changed")
            report["engines"][name].update(column=column, counts=counts.tolist())
    (root / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"rows {plan.spec.frame[1]} | selected {report['selected']} | "
          f"unsafe pairs {banks.audits['packed']['unsafe_pairs']} packed, "
          f"{banks.audits['ordered']['unsafe_pairs']} ordered")
    for name, entry in report["engines"].items():
        print(f"{name} | {entry['packed_clips']} clips | {entry['cancelled_columns']} cancelled columns")
        if example:
            print(f"column 0 {entry['column']} | decoded counts {entry['counts'][0]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("xla", "iree", "both"), default="xla")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    if bool(args.source) != bool(args.weights):
        parser.error("--source and --weights are required together")
    if args.out:
        args.out.mkdir(parents=True)
        experiment(args.out, args)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            experiment(Path(tmp), args)


if __name__ == "__main__":
    main()
