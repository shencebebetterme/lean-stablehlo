#!/usr/bin/env python3
"""Check Qwen2.5-0.5B GQA caches and probe floating-point sensitivity on CPU."""

import argparse
import json
from pathlib import Path
import platform
import sys
import tempfile

import jax
import jaxlib
import numpy as np
import onnx
import onnxruntime as ort
import tokenizers

from check_mlir import require
from minilm_graph import exact
from qwen_graph import Graph, Partition
import qwen_inputs as q
from qwen_intervention import isolate
from qwen_rounding import replace_one
from qwen_kernels import Cache, Kernels, delta, digest, isolate_products, logit_summary


def generate(geometry, ids, limit, execute):
    """Each path starts with no history and consumes its own greedy decisions."""
    cursor = 0
    past = geometry.empty()
    trace = []
    for step in range(limit):
        feed = q.inputs(geometry, ids, past, cursor)
        state = execute(step, feed)
        cursor += len(ids)
        logits = state["logits"]
        require(logits.shape == (1, len(ids), geometry.vocab) and logits.dtype == np.float32,
                "unexpected model logits")
        past = {name: state[port] for name, port in
                zip(geometry.ports("past_key_values"), geometry.ports("present"), strict=True)}
        require(all(x.shape == (1, geometry.kv, cursor, geometry.width) and x.dtype == np.float32
                    for x in past.values()), "unexpected present cache")
        summary = logit_summary(logits)
        trace.append({"live_length": cursor, "block": len(ids), **summary,
                      "cache_sha256": digest(np.stack(list(past.values())))})
        ids = [summary["token"]]
        if ids[0] in q.EOS:
            break
    return trace


class Experiment:
    """Keep just one family of ORT executors resident at a time."""

    def __init__(self, graph, capacity, kernels, products):
        self.g = graph.geometry
        self.graph = graph
        self.capacity = capacity
        self.kernels = kernels
        self.cache = Partition(graph)
        self.products = Partition(graph, products=True) if products else None

    def run(self, cases, save_witness=False):
        for ids, limit in cases.values():
            require(limit > 0 and len(ids) + limit - 1 <= self.capacity <= 32768,
                    "capacity must cover prefill and all requested decode inputs, up to 32768")
        reports = {name: {"input_ids": ids} for name, (ids, _) in cases.items()}
        traces = self.references(cases, reports)

        self.cache.compile(self.graph)
        for name, (tokens, limit) in cases.items():
            reports[name]["cache"] = self.run_cache(tokens, limit, traces[name])
        self.cache.segments.clear()
        if self.products:
            self.products.compile(self.graph)
            for name, (tokens, limit) in cases.items():
                path = self.kernels.directory / f"{name}.npz" if save_witness else None
                reports[name]["products"] = self.run_products(tokens, limit, traces[name], path)
            self.products.segments.clear()
            if "diagnostic" in cases:
                feed, values = traces["diagnostic"][0]
                reports["diagnostic"]["single_ort_score"] = replace_one(self.graph, feed, values, self.kernels)
        return reports

    def references(self, cases, reports):
        traces = {name: [] for name in cases}
        boundaries = self.cache.boundaries | {x for layer in self.graph.layers for x in layer.products()}
        oracle = self.graph.reference(boundaries)
        for name, (tokens, limit) in cases.items():
            def baseline(step, feed, name=name):
                values = oracle(feed)
                traces[name].append((feed, values))
                return values

            reports[name]["ort"] = generate(self.g, tokens, limit, baseline)
        return traces

    def run_cache(self, tokens, limit, reference):
        results = {}
        count = 0
        for plan in ("original", "incremental", "tiled"):
            cache = Cache(self.kernels, self.capacity, plan)

            def execute(step, feed, cache=cache, plan=plan):
                nonlocal count
                state = cache.execute(self.cache, feed)
                if plan != "tiled":
                    expected_feed, expected = reference[step]
                    for name, value in feed.items():
                        exact("autoregressive input " + name, value, expected_feed[name])
                    for name in self.cache.boundaries:
                        exact(f"{plan} step {step} " + name, state[name], expected[name])
                        count += 1
                return state

            results[plan] = generate(self.g, tokens, limit, execute)
            if plan != "tiled":
                require(len(results[plan]) == len(reference), "changed stopping point")
        return {"traces": results, "exact_boundary_checks": count}

    def run_products(self, tokens, limit, reference, save):
        # Fixed operands for local error measurements, followed by three
        # independent generations. Only the latter propagate floating-point drift.
        isolated = [isolate_products(self.products, feed, values, self.kernels) for feed, values in reference]
        traces, logits = {}, {}
        for plan in ("original", "grouped", "tiled"):
            def execute(step, feed, plan=plan):
                def kernel(call, x, y):
                    return (self.kernels.product(call, x, y, plan),)

                state = self.products.execute(feed, kernel)
                if step == 0:
                    logits[plan] = state["logits"]
                return state

            traces[plan] = generate(self.g, tokens, limit, execute)
        a, b = logits["original"], logits["grouped"]
        old, new = traces["original"][0], traces["grouped"][0]
        sensitivity = isolate(self.products, self.kernels, reference[0][0], old, new, save)
        result = {"traces": traces, "isolated": isolated, "single_scalar_intervention": sensitivity,
                  "prefill": {"xla": delta(a, b), "original_vs_ort": delta(a, reference[0][1]["logits"]),
                              "grouped_vs_ort": delta(b, reference[0][1]["logits"])}}
        if old["token"] != new["token"]:
            result["prefill"]["old_minus_new_logit"] = {
                plan: float(logits[plan][0, -1, old["token"]] - logits[plan][0, -1, new["token"]])
                for plan in ("original", "grouped")}
        return result


def summarize(report, tokenizer):
    """A compact, shareable observation. Full per-step checks stay in report.json."""
    result = {"revision": q.REVISION, "weights_sha256": q.FILES[q.WEIGHTS][1],
              "environment": report["environment"], "capacity": report["capacity"],
              "graph": report["graph"], "specializations": len(report["proofs"]), "cases": {}}

    def tokens(steps):
        return [item["token"] for item in steps]

    for name, case in report["cases"].items():
        ids = tokens(case["ort"])
        compact = {"question": case["question"], "prompt_tokens": len(case["input_ids"]),
                   "official_ids": ids, "official_text": tokenizer.decode(ids),
                   "official_prefill_logits_sha256": case["ort"][0]["logits_sha256"],
                   "live_lengths": [item["live_length"] for item in case["ort"]],
                   "cache_exact_boundary_checks": case["cache"]["exact_boundary_checks"],
                   "cache_ids": {k: tokens(v) for k, v in case["cache"]["traces"].items()}}
        if "products" in case:
            products = case["products"]
            measurements = [site for step in products["isolated"] for site in step["sites"]]
            compact["products"] = {
                "ids": {k: tokens(v) for k, v in products["traces"].items()},
                "isolated_sites": len(measurements),
                "isolated_sites_with_bit_changes": sum(s["xla"]["bits_changed"] > 0 for s in measurements),
                "first_difference": products["isolated"][0]["first_difference"],
                "prefill_logits": products["prefill"],
                "single_scalar_intervention": products["single_scalar_intervention"],
            }
        if "single_ort_score" in case:
            compact["single_ort_score"] = case["single_ort_score"]
        result["cases"][name] = compact
    return result


def environment():
    cpu = platform.processor() or platform.machine()
    info = Path("/proc/cpuinfo")
    if info.exists():
        cpu = next((s.split(":", 1)[1].strip() for s in info.read_text().splitlines()
                    if s.startswith("model name")), cpu)
    return {"cpu": cpu, "python": platform.python_version(), "jax": jax.__version__,
            "jaxlib": jaxlib.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__,
            "numpy": np.__version__, "tokenizers": tokenizers.__version__}


def experiment(args, root):
    path, tokenizer = q.load(args.cache, args.download)
    graph = Graph(onnx.load(path, load_external_data=False), q.QWEN)
    kernels = Kernels(q.QWEN, root)
    runner = Experiment(graph, args.capacity, kernels, not args.cache_only)
    questions = {"primary": args.question}
    cases = {"primary": (q.encode(tokenizer, args.question), args.max_new_tokens)}
    if not args.cache_only and not args.no_diagnostic:
        questions["diagnostic"] = q.SENSITIVE
        cases["diagnostic"] = (q.encode(tokenizer, q.SENSITIVE), 1)
    results = runner.run(cases, args.save_witness)
    for name, item in results.items():
        item["question"] = questions[name]
    info = {"original_nodes": len(graph.nodes), "cache": runner.cache.summary()}
    if runner.products:
        info["products"] = runner.products.summary()
    report = {"repository": q.REPO, "revision": q.REVISION, "source_files": q.FILES, "graph": info,
              "environment": environment(), "capacity": runner.capacity, "cases": results, "proofs": kernels.reports}
    summary = summarize(report, tokenizer)
    for name, data in (("report", report), ("summary", summary)):
        (root / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default=Path("qwen-cache"), type=Path)
    parser.add_argument("--download", action="store_true", help="fetch missing digest-pinned files")
    parser.add_argument("--out", type=Path, required=True, help="new directory for MLIR, HLO, proofs and reports")
    parser.add_argument("--question", default=q.CAPITAL, help="plain user message inside the fixed ChatML template")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--capacity", type=int, default=64)
    parser.add_argument("--cache-only", action="store_true", help="skip grouped-dot experiments")
    parser.add_argument("--no-diagnostic", action="store_true", help="omit the second prompt")
    parser.add_argument("--save-witness", action="store_true", help="save local product operands if argmax changes")
    args = parser.parse_args()
    try:
        require(not args.out.exists(), "choose a new --out directory")
        require(not (args.cache_only and args.save_witness), "--save-witness needs the product experiment")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
            root = Path(tmp) / "verified"
            root.mkdir()
            experiment(args, root)
            root.rename(args.out)
    except (ValueError, OSError) as error:
        print(str(error), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
