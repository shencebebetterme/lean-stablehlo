"""Measure both physical banks with compiled probes and check against the static guard."""

from dataclasses import dataclass

import numpy as np

from attention_cpu import compile_cpu, engines
from attention_gate import digest
from check_mlir import require
from fuse_gather import reference
from narrow_gate import Program
from narrow_ir import probe_rows


def probes(k):
    require(k > 0 and k % 2 == 0, "expected positive, even K")
    data = np.zeros((1, probe_rows(k), k), np.uint8)
    data[:, 1, :] = 255
    for row, start in enumerate(range(0, k, 508), 2):
        data[:, row, start:start + 508] = 255
    return data, np.array(255, np.uint8)


def events(bank):
    """Locate clipping at full U8 and both signs, independently of the decoded outputs."""
    result = []
    for first in range(0, len(bank), 256):
        w = bank[first:first + 256].astype(np.int32)
        v = 255 * (w[:, ::2] + w[:, 1::2])
        delta = np.clip(v, -32768, 32767) - v
        for row, pair in zip(*np.nonzero(delta), strict=True):
            k = 2 * int(pair)
            result.append((first + int(row), k, int(w[row, k]), int(w[row, k + 1]), int(delta[row, pair])))
    return result


def prediction(wide, incidents):
    """Only overlapping pairs can contribute a nonzero delta on the aligned binary probes."""
    y = wide.astype(np.int64)
    counts = np.zeros((1, wide.shape[2]), np.int32)
    for channel, k, _, _, delta in incidents:
        y[0, 1, channel] += delta
        y[0, 2 + k // 508, channel] += delta
        counts[0, channel] += 1
    require(y.min() >= -(2**31) and y.max() < 2**31, "saturation model outside i32 range")
    return y.astype(np.int32), counts


def same(label, actual, expected):
    require(actual.dtype == expected.dtype and actual.shape == expected.shape and
            np.array_equal(actual, expected), f"{label} differs in type, shape or value")


def packed_result(values, spec):
    require(len(values) == len(spec.widths), "changed result arity")
    for array, width in zip(values, spec.widths, strict=True):
        require(array.dtype == np.int32 and array.shape == (*spec.frame, width), "changed output signature")
    return np.concatenate(values, axis=2)


@dataclass
class Programs:
    plan: object
    runs: dict
    report: dict

    @classmethod
    def build(cls, plan, backend, root, *, census=True):
        spec = plan.spec
        root.mkdir()
        # These two conditional templates are for *measurement*. They carry no
        # weights, and do not authorize either bank until its own scan succeeds.
        checked = [Program.check(plan, name) for name in ("packed", "ordered")]
        artifacts = {"wide": plan.after}
        if census:
            checked.append(Program.decoder(plan))
            artifacts["source"] = plan.before
        artifacts.update({p.layout: p.data for p in checked})
        ext = spec.container.suffix
        plan.write(root)
        (root / f"source.{ext}").write_bytes(plan.before)
        for p in checked:
            (root / f"{p.layout}.{ext}").write_bytes(p.data)
            (root / f"{p.layout}.lean").write_text(p.proof)
        builds = {}
        runs = {}
        for engine in engines(backend):
            runs[engine] = {}
            for label, data in artifacts.items():
                name = f"{engine}_{label}"
                stem = root / name
                runner = compile_cpu(data, engine, stem, capture_flow=True)
                runs[engine][label] = runner
                if engine == "xla":
                    hlo = stem.with_suffix(".hlo").read_text()
                    builds[name] = {op: hlo.count(f" {op}(") for op in
                                    ("dot", "gather", "slice", "clamp", "reduce", "remainder")}
                else:
                    flow = stem.with_suffix(".flow.mlir").read_text()
                    builds[name] = {"dispatches": flow.count("flow.dispatch @"),
                                    "vmfb_bytes": len(runner.binary), "vmfb_sha256": digest(runner.binary)}
        report = {**plan.report(), "compiler": builds,
                  "artifacts": {name: digest(data) for name, data in artifacts.items()}}
        return cls(plan, runs, report)


def measure(programs, weights, banks):
    """Use the same input for arithmetic comparisons and realign the ordered physical windows."""
    plan = programs.plan
    spec = plan.spec
    x, z = probes(spec.depth)
    ordered_x = np.empty_like(x)
    ordered_x[:, :, list(spec.indices)] = x
    same("ordered window inversion", np.take(ordered_x, spec.indices, axis=2), x)
    inputs = {"packed": x, "ordered": ordered_x}
    oracles, counts, hits = {}, {}, {}
    for layout, u in inputs.items():
        bank, _ = banks.parameters(layout)
        hits[layout] = events(bank)
        audit = banks.audits[layout]
        wide = packed_result(reference(plan, u, z, weights), spec)
        oracles[layout], counts[layout] = prediction(wide, hits[layout])
        require(len(hits[layout]) == audit["unsafe_pairs"] and
                np.count_nonzero(counts[layout]) == audit["affected_rows"], "endpoint census mismatch")
        if layout == "packed":
            oracles["source"] = oracles["wide"] = wide
    result = {}
    selected = banks.choose("auto")
    for engine, fns in programs.runs.items():
        matrices, observed = {}, {}
        for label in ("source", "wide", "packed", "ordered"):
            args = weights if label == "source" else banks.parameters("ordered" if label == "ordered" else "packed")
            u = inputs["ordered"] if label == "ordered" else x
            y = matrices[label] = packed_result(fns[label](u, z, *args), spec)
            same(f"{engine}/{label} projection", y, oracles[label])
            (decoded,) = fns["decoder"](y)
            residues = (-2 * y.astype(np.int64)) % 255
            same(f"{engine}/{label} decoder", decoded, residues[:, 2:].sum(axis=1, dtype=np.int32))
            same(f"{engine}/{label} counts", decoded, counts.get(label, np.zeros_like(decoded)))
            require(not residues[:, 0].any() and np.array_equal(decoded % 255, residues[:, 1]),
                    "unexpected anchor residue")
            observed[label] = decoded
        # ordered above sees physically aligned windows. Re-run with the exact
        # same logical activation as the packed path to check actual repair.
        y = packed_result(fns["ordered"](x, z, *banks.parameters("ordered")), spec)
        matrices["same_input_ordered"] = y
        if banks.audits["ordered"]["native_accepted"]:
            same("ordered repair", y, oracles["wide"])
        if selected:
            auto = matrices["packed"] if selected == "packed" else y
            same("automatic repair", auto, oracles["wide"])
            matrices["auto"] = auto
        result[engine] = {"matrices": matrices, "observed": observed}
    return result, hits
