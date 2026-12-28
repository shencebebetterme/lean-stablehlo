"""Specialize the checked programs once per projection family and token count."""

from hashlib import sha256
import re

import jax
from jax import export
import numpy as np

from attention_cpu import compile_cpu, engines
from check_mlir import require
from gather_gate import Plan, archive, bind, producer, read_arrays
import gather_pairs
from minilm_graph import exact
from qwen_kernels import delta
from replay_qwen import generate


def specialize(site, frame):
    shape = jax.ShapeDtypeStruct
    args = [shape((*frame, len(site.indices)), np.uint8), shape((), np.uint8),
            *(shape(w.shape, w.dtype) for w in site.weights)]
    data = export.export(producer(site.indices))(*args).mlir_module_serialized
    plan = Plan.check(data)
    require((plan.spec.frame, plan.spec.widths, plan.spec.indices) == (frame, site.widths, site.indices),
            "portable export does not match ONNX site")
    return plan


def compile_projection(data, engine, stem):
    """Collect structural evidence from the same invocations used for execution."""
    program = compile_cpu(data, engine, stem, capture_flow=True)
    if engine == "xla":
        hlo = stem.with_suffix(".hlo").read_text()
        evidence = {op: hlo.count(f" {op}(") for op in ("gather", "reduce", "dot", "slice")}
    else:
        flow = stem.with_suffix(".flow.mlir").read_text()
        dispatches = re.findall(r"flow\.dispatch (@[^ (]+)\(", flow)
        require(dispatches, "missing dispatches in IREE Flow IR")
        evidence = {"dispatches": dispatches, "vmfb_bytes": len(program.binary),
                    "vmfb_sha256": sha256(program.binary).hexdigest()}
    return program, evidence


class Suite:
    def __init__(self, sites, backend, directory):
        self.sites = {s.call: s for s in sites}
        self.engines = engines(backend)
        self.root = directory
        self.programs, self.packed = {}, {}
        self.plans, self.bindings = {}, []
        self.controls = {f"stale_{c.kind}{c.layer}": c for c in self.sites
                         if (c.layer, c.kind) in ((0, "qkv"), (3, "output"))}
        self.faults, self.pulses, self.audits = {}, {}, []

    def build(self, frames, prefill, save):
        for frame in sorted(frames):
            templates = {}
            for call, site in self.sites.items():
                key = (call.kind, frame)
                label = f"{call.kind}_{frame[0]}x{frame[1]}"
                if key not in templates:
                    plan = templates[key] = specialize(site, frame)
                    evidence = {}
                    self.plans[label] = {**plan.report(), "compiler": evidence}
                    dest = self.root / label
                    dest.mkdir()
                    (dest / "source.stablehlo").write_bytes(plan.before)
                    plan.write(dest)
                    for engine in self.engines:
                        for path, data in (("source", plan.before), ("packed", plan.after)):
                            name = f"{engine}_{path}"
                            program, evidence[name] = compile_projection(data, engine, dest / name)
                            self.programs[engine, path, key] = program
                plan = templates[key]
                require((site.widths, site.indices) == (plan.spec.widths, plan.spec.indices),
                        "order or shape changed between layers")
                binding = bind(plan, site.weights)
                require(binding.payload is not None, "packed weight or sum was rejected")
                self.bindings.append({"plan": label, "layer": call.layer, **binding.report})
                bank, sums = read_arrays(binding.payload, ("bank", "sums"))
                if call in self.packed:
                    for a, b in zip(self.packed[call], (bank, sums), strict=True):
                        exact("packing depends on token count", a, b)
                else:
                    self.packed[call] = bank, sums
                    self.audits.append({"kind": call.kind, "layer": call.layer,
                                        "ordered_raw": gather_pairs.audit(plan, np.concatenate(site.weights), "raw"),
                                        "packed_raw": gather_pairs.audit(plan, bank, "raw"),
                                        "packed_centered": gather_pairs.audit(plan, bank, "centered")})
                if frame == prefill[call.inputs[0]].shape[:2]:
                    name = f"stale_{call.kind}{call.layer}"
                    if save and ((call.layer, call.kind) == (0, "gate_up") or name in self.controls):
                        dest = self.root / label
                        np.savez(dest / "weights.npz", **{f"w{i}": w for i, w in enumerate(site.weights)})
                        np.savez(dest / "inputs.npz", activation=prefill[call.inputs[0]], zero=prefill[call.inputs[1]])
                        (dest / "packed.npz").write_bytes(binding.payload)
                    if name in self.controls:
                        self.faults[name], self.pulses[name] = self.pulse_test(name, plan, site, sums, save)
            print(f"checked {len(self.sites)} banks for {frame}", flush=True)

    def pulse_test(self, name, plan, site, sums, save):
        """Deliberately bypass a refusal in this test only, never in the CLI."""
        stale = np.concatenate(site.weights)
        payload = archive(stale, sums)
        denial = bind(plan, site.weights, payload)
        require(denial.payload is None, "unchanged ordered bytes must be rejected")
        (self.root / f"{name}.lean").write_text(denial.proof)
        if save:
            out = self.root / name
            out.mkdir()
            (out / "packed.npz").write_bytes(payload)
            (out / "optimized.stablehlo").write_bytes(plan.after)
        witness = denial.report["witness"]
        x = np.full((*plan.spec.frame, plan.spec.depth), 128, np.uint8)
        x[0, 0, witness["activation_k"]] = 129
        z = np.array(witness["zero"], np.uint8)
        measured = {}
        for engine in self.engines:
            values = {}
            for mode, params in (("source", site.weights), ("packed", self.packed[site.call]),
                                 ("stale", (stale, sums))):
                fn = self.programs[engine, "source" if mode == "source" else "packed",
                                   (site.call.kind, plan.spec.frame)]
                result = fn(x, z, *params)
                values[mode] = int(result[witness["port"]][0, 0, witness["channel"]])
                require(values[mode] == witness["new" if mode == "stale" else "old"],
                        "compiled pulse does not match the byte witness")
            measured[engine] = values
        return (stale, sums), {**denial.report, "pulse": measured}

    def pair_totals(self):
        result = {}
        for name in ("ordered_raw", "packed_raw", "packed_centered"):
            entries = [a[name] for a in self.audits]
            counts = {key: sum(a[key] for a in entries) for key in ("pairs", "unsafe_pairs", "affected_rows")}
            result[name] = {**counts, "unsafe_sites": sum(not a["native_accepted"] for a in entries)}
        return result

    def generate(self, graph, cuts, engine, mode, tokens, limit, references):
        """The callback supplies every MatMulInteger output. Never inject oracle values."""
        control = self.controls.get(mode)
        require(control or mode in ("source", "packed"), "unknown projection mode")
        checks = {"cut_tensors": 0, "projection_values": 0}
        outputs = sha256()

        def execute(step, feed):
            def replace(call, x, z):
                site = self.sites[call]
                require(x.ndim == 3 and x.dtype == np.uint8 and x.shape[-1] == len(site.indices)
                        and z.shape == () and z.dtype == np.uint8, "unexpected ONNX projection arguments")
                path = "source" if mode == "source" else "packed"
                params = site.weights if path == "source" else self.packed[call]
                if step == 0 and call == control:
                    params = self.faults[mode]
                program = self.programs[engine, path, (call.kind, x.shape[:2])]
                result = program(x, z, *params)
                require(len(result) == len(site.widths), "wrong number of projection outputs")
                for y, width in zip(result, site.widths, strict=True):
                    require(y.shape == (*x.shape[:2], width) and y.dtype == np.int32, "wrong projection result ABI")
                    outputs.update(y.tobytes())
                    checks["projection_values"] += y.size
                return result

            state = cuts.execute(feed, replace)
            if control:
                if step == 0:
                    checks["prefill_logits"] = delta(state["logits"], references[0]["logits"])
                    changed = sum(int(np.count_nonzero(state[n] != references[0][n]))
                                  for n in control.outputs)
                    checks["prefill_projection_changed"] = changed
                    a = references[0]["logits"][0, -1]
                    b = state["logits"][0, -1]
                    u, v = int(a.argmax()), int(b.argmax())
                    if u != v:
                        checks["old_minus_new_logit"] = {"correct": float(a[u]-a[v]), "stale": float(b[u]-b[v])}
            else:
                for name in cuts.boundaries:
                    exact(f"{engine}/{mode} step {step} {name}", state[name], references[step][name])
                    checks["cut_tensors"] += 1
            return state

        trace = generate(graph.geometry, tokens, limit, execute)
        if not control:
            require(len(trace) == len(references), "stopping point changed")
        return {"trace": trace, "projection_sha256": outputs.hexdigest(), **checks}


def paired(x, z, weight):
    """Numerical model of adjacent u8×i8 products with a saturating signed word sum."""
    exact_pairs = (x.astype(np.int64) * weight).reshape(-1, 2).sum(axis=1)
    clipped = np.clip(exact_pairs, -32768, 32767)
    correction = int(z) * int(weight.sum())
    return {"exact": int(exact_pairs.sum()) - correction, "saturated": int(clipped.sum()) - correction,
            "clipped_pairs": np.flatnonzero(clipped != exact_pairs).tolist()}


def caution(suite, refs):
    """Evaluate the known pair on the actual down-projection input."""
    site = next(s for s in suite.sites.values() if (s.call.layer, s.call.kind) == (3, "down"))
    x, zero = (refs[n] for n in site.call.inputs)
    row, channel = 25, 62
    if x.shape[1] <= row:
        return None
    u = x[0, row]
    original = paired(u[list(site.indices)], zero, site.weights[0][channel])
    weight = suite.packed[site.call][0][channel]
    packed = paired(u, zero, weight)
    require(original["exact"] == packed["exact"] == int(refs[site.call.outputs[0]][0, row, channel]),
            "ordered ORT projection disagrees with exact signed accumulation")
    start = 2246
    return {"layer": 3, "kind": "down", "row": row, "channel": channel, "zero": int(zero), "k": start,
            "activation": u[start:start+2].tolist(), "weight": weight[start:start+2].tolist(),
            "ordered": original, "packed": packed}
