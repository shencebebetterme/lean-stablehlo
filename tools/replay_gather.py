#!/usr/bin/env python3
"""Reproduce a non-involutive order and two independent, typed parameter faults."""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from attention_cpu import compile_cpu, engines
from check_mlir import ROOT, require
from fuse_gather import reference
from gather_gate import Plan, archive, bind, producer, read_arrays
from replay_qkv import compare, interpret, lower


def fixture():
    x = np.array([[[128, 129, 128, 128], [0, 255, 127, 128], [188, 205, 132, 220]]], np.uint8)
    z = np.array(127, np.uint8)
    weights = (np.array([[1, 2, 3, 4], [-1, -2, -3, -4]], np.int8), np.array([[127, -128, 1, 0]], np.int8))
    data = lower(producer((1, 2, 0, 3)), x, z, *weights).encode()
    return data, weights, x, z


def examples(files, write):
    for name, data in files.items():
        path = ROOT / "examples/gather" / name
        if write:
            path.write_bytes(data)
        else:
            require(path.read_bytes() == data, f"stale gather example {path}")


def demonstrate(backend, root, write=False):
    data, weights, x, z = fixture()
    plan = Plan.check(data)
    good = bind(plan, weights)
    require(good.payload is not None, "positive fixture refused")
    bank, sums = read_arrays(good.payload, ("bank", "sums"))
    stale = archive(np.concatenate(weights), sums)
    wrong_sum = archive(bank, sums + np.array([1, 0, 0], np.int32))
    files = {"source.mlir": data, "optimized.mlir": plan.after, "packed.lean": plan.proof.encode()}
    if root:
        (root / "source.mlir").write_bytes(data)
        np.savez(root / "weights.npz", w0=weights[0], w1=weights[1])
        np.savez(root / "inputs.npz", activation=x, zero=z)
        plan.write(root)
        (root / "packed.npz").write_bytes(good.payload)
    runners = {"interpreter": tuple((lambda *args, t=t: interpret(t, *args)) for t in (data, plan.after))}
    for engine in engines(backend):
        runners[engine] = tuple(compile_cpu(t, engine, root / f"{engine}_{name}" if root else None)
                                for name, t in (("source", data), ("packed", plan.after)))
    oracle = reference(plan, x, z, weights)
    for source, target in runners.values():
        compare(source(x, z, *weights), oracle)
        compare(target(x, z, bank, sums), oracle)
    result = {"verified": list(runners), "projection_values": sum(y.size for y in oracle)}
    for label, payload in (("stale", stale), ("wrong_sum", wrong_sum)):
        denial = bind(plan, weights, payload)
        require(denial.payload is None, "invalid binding accepted")
        files[label + ".lean"] = denial.proof.encode()
        witness = denial.report["witness"]
        pulse = np.full_like(x, 128)
        if label == "stale":
            pulse[0, 0, witness["activation_k"]] = 129
        zero = np.array(witness["zero"], np.uint8)
        if root:
            folder = root / label
            folder.mkdir()
            (folder / "packed.npz").write_bytes(payload)
            (folder / "optimized.mlir").write_bytes(plan.after)
            (folder / "refusal.lean").write_text(denial.proof)
            np.savez(folder / "inputs.npz", activation=pulse, zero=zero)
        # Deliberately execute a rejected data binding inside this fixture only.
        wrong = read_arrays(payload, ("bank", "sums"))
        for source, target in runners.values():
            before = source(pulse, zero, *weights)
            after = target(pulse, zero, *wrong)
            observed = [int(y[witness["port"]][0, 0, witness["channel"]]) for y in (before, after)]
            require(observed == [witness["old"], witness["new"]], "compiled result contradicts witness")
        result[label] = witness
    examples(files, write)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("xla", "iree", "both"), default="xla")
    parser.add_argument("--out", type=Path, help="new directory for the good and deliberately faulty examples")
    parser.add_argument("--write-examples", action="store_true")
    args = parser.parse_args()
    if args.out:
        require(not args.out.exists(), "choose a new --out directory")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
            root = Path(tmp) / "demo"
            root.mkdir()
            result = demonstrate(args.backend, root, args.write_examples)
            root.rename(args.out)
    else:
        result = demonstrate(args.backend, None, args.write_examples)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
