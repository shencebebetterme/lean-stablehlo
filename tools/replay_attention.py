#!/usr/bin/env python3
"""Produce a complete JAX attention graph and exercise the translation validator.

The key and query are already scaled, as at the ONNX projection boundary.
Only this controlled test harness executes a deliberately rejected program.
"""

import argparse
from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path

import jax
from jax import export
import jax.numpy as jnp
import numpy as np

from attention_cpu import compile_cpu, difference, engines, versions
from attention_gate import propose, validate
from attention_ir import Container
from check_mlir import ROOT, require


@jax.jit
def attention(query, key, value, bias):
    groups = query.shape[1] // key.shape[1]
    keys = jnp.repeat(key, groups, axis=1).swapaxes(-1, -2)
    probabilities = jax.nn.softmax(query @ keys + bias, axis=-1)
    return probabilities @ jnp.repeat(value, groups, axis=1)


def abstract(shapes):
    return tuple(jax.ShapeDtypeStruct(shape, np.float32) for shape in shapes)


def portable(shapes):
    # The StableHLO portable artifact, separate from the outer Exported object.
    return export.export(attention)(*abstract(shapes)).mlir_module_serialized


def artifacts(shapes):
    module = attention.lower(*abstract(shapes)).compiler_ir("stablehlo")
    buf = BytesIO()
    module.operation.write_bytecode(buf)
    return {"text": str(module).encode(), "bytecode": buf.getvalue(), "portable": portable(shapes)}


@dataclass
class Plans:
    data: dict
    checks: dict

    @classmethod
    def checked(cls, source):
        hoist = validate(source)
        grouped = validate(source, "grouped", allow_same_inputs=True)
        wrong = propose(source, "hoist", tiled=True)
        rejected = validate(source, candidate=wrong)
        require(hoist.code == grouped.code == 0 and grouped.intermediate == hoist.output,
                "the checked intermediate changed")
        require(rejected.code == 1 and rejected.output is None, "expected a typed negative control")
        return cls({"source": source, "hoist": hoist.output, "grouped": grouped.output, "tiled": wrong},
                   {"hoist": hoist, "grouped": grouped, "tiled": rejected})

    def compile(self, backend, root=None):
        executables = {}
        for name, data in self.data.items():
            path = root / f"{backend}_{name}" if root and name != "tiled" else None
            executables[name] = compile_cpu(data, backend, path)
        return executables

    def write(self, root):
        root.mkdir()
        ext = Container.detect(self.data["source"]).suffix
        for name, data in self.data.items():
            if name != "tiled":
                (root / f"{name}.{ext}").write_bytes(data)
        for name, check in self.checks.items():
            (root / f"{name}.lean").write_text(check.proof)
            (root / f"{name}.json").write_text(json.dumps(check.report, indent=2) + "\n")


def fixture():
    rng = np.random.default_rng(14)
    q, k, v = [rng.normal(size=(1, h, 26, 64)).astype(np.float32) for h in (14, 2, 2)]
    mask = np.triu(np.full((1, 1, 26, 26), -1e4, np.float32), 1)
    return q, k, v, mask


def examples(plans, write):
    # Only these small, synthetic text fixtures include a rejected candidate.
    directory = ROOT / "examples/attention"
    if write:
        directory.mkdir(exist_ok=True)
    files = {f"{name}.mlir": data for name, data in plans.data.items()}
    files.update({f"{name}.lean": check.proof.encode() for name, check in plans.checks.items()})
    files["grouped.json"] = (json.dumps(plans.checks["grouped"].report, indent=2) + "\n").encode()
    for name, data in files.items():
        path = directory / name
        if write:
            path.write_bytes(data)
        else:
            require(path.read_bytes() == data, f"stale attention fixture {name}")


def replay(backend, root=None, write=False):
    arrays = fixture()
    if root:
        root.mkdir(parents=True)
        np.savez(root / "inputs.npz", **{f"arg{i}": x for i, x in enumerate(arrays)})
    result = {"versions": versions(backend), "formats": {}}
    for kind, artifact in artifacts([x.shape for x in arrays]).items():
        plans = Plans.checked(artifact)
        if kind == "text":
            examples(plans, write)
        directory = root / kind if root else None
        if directory:
            plans.write(directory)
        observations = {}
        for engine in engines(backend):
            runners = plans.compile(engine, directory)
            before, = runners["source"](*arrays)
            observations[engine] = {}
            for mode in ("hoist", "grouped", "tiled"):
                after, = runners[mode](*arrays)
                diff = difference(before, after)
                if mode == "tiled":
                    require(diff["changed"] > 0, "negative control failed to change the attention output")
                observations[engine][mode] = diff
        result["formats"][kind] = observations
    if root:
        (root / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new directory to store producer inputs and checked artifacts")
    parser.add_argument("--backend", choices=("xla", "iree", "both"), default="xla")
    parser.add_argument("--write-examples", action="store_true")
    args = parser.parse_args()
    report = replay(args.backend, args.out, args.write_examples)
    print(json.dumps({"versions": report["versions"], "changed_elements": {
        fmt: {backend: {mode: value["changed"] for mode, value in checks.items()}
              for backend, checks in engines.items()} for fmt, engines in report["formats"].items()}}, indent=2))


if __name__ == "__main__":
    main()
