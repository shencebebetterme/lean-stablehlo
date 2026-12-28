#!/usr/bin/env python3
"""A pure layout change can affect the numerical kernel selected downstream."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from attention_cpu import compile_cpu, difference, engines, versions
from attention_gate import validate
from check_mlir import ROOT, require, stablehlo
from proof_gate import require_kernel
from replay_attention import attention
from replay_qkv import interpret, lower


def fixture():
    """One dot with nonzero terms 2**24, 1, -2**24 competes against 1/2."""
    q = np.zeros((2, 4, 1, 8), np.float32)
    k = np.zeros((2, 2, 2, 8), np.float32)
    v = np.zeros_like(k)
    bias = np.zeros((2, 1, 1, 2), np.float32)
    q[0, 0, 0] = 1
    k[0, 0, 0, :3] = (2**24, 1, -(2**24))
    v[0, 0, 0, 0] = v[0, 0, 1, 1] = 1
    bias[:, 0, 0, 1] = 0.5
    return q, k, v, bias


def certificate(query, key):
    """Lean checks both the exact total and two rounded parenthesizations."""
    q, k = (t[0, 0, 0].view(np.uint32) for t in (query, key))
    pairs = ",\n    ".join(f"(0x{a:08x}, 0x{b:08x})" for a, b in zip(q, k, strict=True))
    proof = f"""import StableHLO.RoundingOrder
open StableHLO.Binary32 StableHLO.Reduction

def score : Sample :=
  ⟨[
    {pairs}
  ], 1, 1, 0x3f800000⟩

theorem checked :
    score.Correct ∧ score.inputs = (Cancellation.terms 5).map (fun w => (0x3f800000, w)) ∧
    ∃ l r : Schedule Nat, l.inputs = score.inputs.map Prod.snd ∧ r.inputs = score.inputs.map Prod.snd ∧
      RoundedSum l 0 ∧ RoundedSum r score.nearest ∧ scaled 0 ≠ scaled score.nearest :=
  ⟨score.correct (by decide +kernel), rfl, Cancellation.schedules 5⟩

#print axioms checked
"""
    require_kernel(proof, "checked")
    return proof


def key_layout(k):
    return jnp.repeat(k, 2, axis=1).swapaxes(-1, -2)


def product(q, k):
    return q @ key_layout(k)


def observe(inputs, backend, programs, stage, root):
    outputs = []
    for name, data in programs.items():
        path = root / f"{backend}_{stage}_{name}" if root else None
        if backend == "interpreter":
            result, = interpret(data.decode(), *inputs)
        else:
            result, = compile_cpu(data, backend, path)(*inputs)
        outputs.append(result)
    diff = difference(*outputs)
    if stage == "keys":
        expected = np.repeat(inputs[0], 2, axis=1).swapaxes(-1, -2)
        for x in outputs:
            np.testing.assert_array_equal(x, expected, strict=True)
        require(diff["changed"] == 0, "key layout changed in the standalone control")
    else:
        diff["first_pair"] = [x[0, 0, 0, :2].tolist() for x in outputs]
        if stage == "attention":
            diff["first_argmax"] = [int(x[0, 0, 0].argmax()) for x in outputs]
    return diff


def replay(backend, root=None, write=False):
    arrays = fixture()
    q, k = arrays[:2]
    score = certificate(q, k)
    if root:
        root.mkdir(parents=True)
        np.savez(root / "inputs.npz", **{f"arg{i}": x for i, x in enumerate(arrays)})
    report = {"versions": {**versions(backend), "stablehlo": stablehlo.get_current_version()}, "controls": {}}
    evaluators = ("interpreter", *engines(backend))
    # Each control is compiled independently. Diagnostic outputs can alter lowering.
    for stage, fn, inputs in (("keys", jax.jit(key_layout), (k,)), ("scores", jax.jit(product), (q, k)),
                              ("attention", attention, arrays)):
        source = lower(fn, *inputs).encode()
        checked = validate(source)
        require(checked.code == 0, "expected a checked layout rewrite")
        programs = {"source": source, "hoist": checked.output}
        report["controls"][stage] = {
            "validation": checked.report,
            "execution": {engine: observe(inputs, engine, programs, stage, root)
                          for engine in evaluators},
        }
        if stage == "attention":
            files = {"source.mlir": source, "hoist.mlir": checked.output,
                     "hoist.lean": checked.proof.encode(), "score.lean": score.encode()}
            expected = ROOT / "examples/attention/roundoff"
            if write:
                expected.mkdir(exist_ok=True)
            for name, data in files.items():
                if root:
                    (root / name).write_bytes(data)
                if write:
                    (expected / name).write_bytes(data)
                else:
                    require((expected / name).read_bytes() == data, f"stale roundoff fixture {name}")
        elif root:
            for name, data in programs.items():
                (root / f"{stage}_{name}.mlir").write_bytes(data)
            (root / f"{stage}.lean").write_text(checked.proof)
    if root:
        (root / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("xla", "iree", "both"), default="xla")
    parser.add_argument("--out", type=Path, help="new directory for the experiment and actual CLI inputs")
    parser.add_argument("--write-examples", action="store_true")
    args = parser.parse_args()
    report = replay(args.backend, args.out, args.write_examples)
    for backend, result in report["controls"]["attention"]["execution"].items():
        print(backend, "changed elements", result["changed"], "first argmax", result["first_argmax"])


if __name__ == "__main__":
    main()
