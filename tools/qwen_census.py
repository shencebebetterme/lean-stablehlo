"""Bridge explicit StableHLO partials to the Qwen ONNX projection census."""

from collections import Counter
import json
import struct

import numpy as np
import onnx
from onnx import TensorProto, helper

from attention_cpu import engines
from attention_gate import digest
from check_mlir import require
from gather_gate import native
from minilm_graph import exact, run, session
from narrow_gate import Banks
from narrow_ir import probe_rows
from pair_census import Programs, measure, probes
from qwen_gather import specialize
import qwen_ordered


def ports(path):
    model = onnx.load(path, load_external_data=False)
    matrices = qwen_ordered.original_weights(model)
    order = {op.output[0]: i for i, op in enumerate(model.graph.node) if op.op_type == "MatMulInteger"}
    require(len(order) == len(matrices) == 168, "wrong projection count")
    return order, matrices


def quantizer(k):
    """Run an actual ONNX DynamicQuantizeLinear on the binary float probe."""
    expected, zero = probes(k)
    shape = list(expected.shape)
    graph = helper.make_graph(
        [helper.make_node("DynamicQuantizeLinear", ["x"], ["u", "s", "z"])], "probe",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("u", TensorProto.UINT8, shape),
         helper.make_tensor_value_info("s", TensorProto.FLOAT, []),
         helper.make_tensor_value_info("z", TensorProto.UINT8, [])],
    )
    model = helper.make_model(graph, ir_version=10, opset_imports=[helper.make_opsetid("", 14)])
    onnx.checker.check_model(model)
    x = expected.astype(np.float32) - 255
    values = run(session(model), {"x": x})
    exact("probe bytes", values["u"], expected)
    exact("probe scale", values["s"], np.array(1, np.float32))
    exact("probe zero point", values["z"], zero)
    return {"rows": shape[1], "scale": 1, "zero": 255, "f32_sha256": digest(x.astype("<f4").tobytes()),
            "u8_sha256": digest(values["u"].tobytes())}


def split(ports, site, arrays):
    cuts = np.cumsum(site.widths[:-1])
    return {ports[key]: value for key, value in
            zip(site.call.outputs, np.split(arrays[0], cuts, axis=-1), strict=True)}


def incidents(ports, site, hits):
    start = 0
    for port, width in zip(site.call.outputs, site.widths, strict=True):
        for channel, k, a, b, delta in hits:
            if start <= channel < start + width:
                yield [ports[port], channel - start, k, a, b, delta]
        start += width


def excerpt(matrices, counts):
    """Serialize all observed rows for every affected (node,channel) in ONNX order."""
    out = bytearray()
    for node in sorted(counts):
        y = matrices[node]
        for j in np.flatnonzero(counts[node]).tolist():
            out.extend(struct.pack("<IIBH", node, j, y.shape[0], int(counts[node][j])))
            out.extend(y[:, j].astype("<i4", copy=False).tobytes())
    return bytes(out)


def compare(reference, results, observed, hits):
    """Optional byte-for-byte cross-project comparison. No external runner is invoked."""
    files = {"wide": "wide", "paired": "packed"}
    for name, key in files.items():
        require(results[key] == (reference / f"{name}.i32").read_bytes(), f"different census stream {name}")
    for name in ("host", "host-opt", "haswell", "haswell-opt", "dnnl", "raw"):
        path = reference / f"{name}.i32"
        if path.is_file():
            data = path.read_bytes()
            matches = [key for key in ("wide", "packed") if results[key] == data]
            require(len(matches) == 1, f"{name} must match exactly one arithmetic mode")
            files[name] = matches[0]
    path = reference / "observed.bin"
    if path.exists():
        require(observed == path.read_bytes(), "different observed columns")
        files["observed.bin"] = "observed columns"
    require(hits == json.loads((reference / "incidents.json").read_text()), "different static pair positions")
    return {**files, "incidents.json": "pair positions"}


def summarize(root, engine, records, hits, reference):
    matrices, counts = records
    require(all(len(ports) == 168 for ports in [*matrices.values(), *counts.values()]), "missing ports")
    streams = {label: b"".join(ports[i].astype("<i4", copy=False).tobytes() for i in sorted(ports))
               for label, ports in matrices.items()}
    clips = counts["packed"]
    measured = Counter({(i, int(j)): int(row[j]) for i, row in clips.items() for j in np.flatnonzero(row)})
    require(measured == Counter((i, j) for i, j, *_ in hits), "decoded count differs from physical locations")
    visible = excerpt(matrices["packed"], clips)
    prefix = root / engine
    prefix.mkdir()
    (prefix / "observed.bin").write_bytes(visible)
    for label, data in streams.items():
        (prefix / f"{label}.i32").write_bytes(data)
    changed = sum(int(np.count_nonzero(y != matrices["wide"][i])) for i, y in matrices["packed"].items())
    info = {"sha256": {k: digest(v) for k, v in streams.items()}, "observed_sha256": digest(visible),
            "output_elements": len(streams["wide"]) // 4, "packed_different": changed,
            "unsafe_pairs": {k: sum(int(y.sum()) for y in arrays.values()) for k, arrays in counts.items()},
            "affected_columns": len(measured), "affected_projections": len({n for n, _ in measured}),
            "max_per_column": max(measured.values(), default=0)}
    if reference:
        info["external_match"] = compare(reference, streams, visible, hits)
    return info


class Suite:
    def __init__(self, sites, root, backend):
        self.sites = {s.call: s for s in sites}
        self.backend = backend
        self.root = root
        self.engines = engines(backend)
        self.banks, self.programs = {}, {}
        self.bindings = []
        self.weight_checks = 0
        self.artifacts = {}

    def prepare(self, site, rows, *, census):
        key = site.call.kind, rows
        if key not in self.programs:
            plan = specialize(site, (1, rows))
            label = f"{key[0]}_1x{rows}"
            programs = Programs.build(plan, self.backend, self.root / label, census=census)
            self.programs[key] = programs
            self.artifacts[label] = programs.report
            print(f"compiled {label}", flush=True)
        programs = self.programs[key]
        plan = programs.plan
        require((plan.spec.widths, plan.spec.indices) == (site.widths, site.indices),
                "projection shape or index order changed between layers")
        if census:
            self.banks[site.call] = Banks.check(plan, site.weights)
        bank = self.banks[site.call]
        if not census:
            require(native(plan.request, bank.ordered.tobytes(), bank.packed.tobytes(),
                           bank.sums.astype("<i4", copy=False).tobytes()), "frame-specific binding failure")
        self.weight_checks += 1
        return programs, bank

    def census(self, order, expected, reference):
        records = {e: ({}, {}) for e in self.engines}
        hits = []
        depths = sorted({len(site.indices) for site in self.sites.values()})
        quantizers = {k: quantizer(k) for k in depths}
        for call, site in self.sites.items():
            rows = probe_rows(len(site.indices))
            programs, banks = self.prepare(site, rows, census=True)
            require(banks.audits["ordered"]["native_accepted"], "ordered deployment no longer safe")
            result, pair_hits = measure(programs, site.weights, banks)
            self.bindings.append({"kind": call.kind, "layer": call.layer, "data": banks.data,
                                  "ports": [order[k] for k in call.outputs], "audits": banks.audits,
                                  "selected": banks.choose("auto")})
            hits.extend(incidents(order, site, pair_hits["packed"]))
            for engine, observed in result.items():
                for group, record in zip(("matrices", "observed"), records[engine], strict=True):
                    for label, array in observed[group].items():
                        record.setdefault(label, {}).update(split(order, site, array))
            if len(self.bindings) % 16 == 0:
                print(f"counted {len(self.bindings)}/{len(self.sites)} groups", flush=True)
        qwen_ordered.compare_weights(self.sites.values(), {k: b.parameters("packed") for k, b in self.banks.items()},
                                     expected)
        hits.sort(key=lambda r: (r[0], r[2], r[1]))
        (self.root / "incidents.json").write_text(json.dumps(hits, indent=2) + "\n")
        summaries = {e: summarize(self.root, e, records[e], hits, reference) for e in self.engines}
        require(all(summary == summaries[self.engines[0]] for summary in summaries.values()),
                "compiled census backends disagree")
        summary = summaries[self.engines[0]]
        require((len(hits), summary["affected_columns"], summary["affected_projections"]) == (715, 539, 123),
                "unexpected pinned Qwen pair counts")
        return {"quantizers": quantizers, "groups": len(self.banks), "projections": len(order),
                "columns": sum(len(b.sums) for b in self.banks.values()),
                "pairs": sum(b.packed.size // 2 for b in self.banks.values()),
                "selection": dict(Counter(b.choose("auto") for b in self.banks.values())),
                "engines": summaries}

    def frames(self, rows):
        for n in sorted(rows):
            for site in self.sites.values():
                self.prepare(site, n, census=False)
