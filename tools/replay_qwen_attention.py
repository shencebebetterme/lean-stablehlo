#!/usr/bin/env python3
"""Run exported attention graphs at every layer of the pinned Qwen ONNX model."""

import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import onnx

from attention_cpu import difference, engines, versions
from attention_ir import Container
from check_mlir import require
from minilm_graph import exact
from qwen_graph import Graph, Partition
import qwen_inputs as q
from replay_attention import Plans, portable
from replay_qwen import environment, generate


VARIANTS = ("source", "hoist", "grouped", "tiled")
MUSIC = "What do you think of music?"


class Attention:
    """Compile a separate portable module for each pair of query and KV lengths."""

    def __init__(self, graph, backend, directory=None, save_inputs=False):
        self.graph = graph
        self.g = graph.geometry
        self.partition = Partition(graph, attention=True)
        self.backends = engines(backend)
        self.directory = directory
        self.save_inputs = save_inputs
        self.executables = {}
        self.specializations = {}

    def runners(self, arrays):
        shapes = tuple(x.shape for x in arrays)
        if shapes not in self.executables:
            query, key, value, bias = shapes
            name = f"attention_{query[2]}_{key[2]}"
            require(key == value == (1, self.g.kv, key[2], self.g.width)
                    and query == (1, self.g.heads, query[2], self.g.width)
                    and bias == (1, 1, query[2], key[2])
                    and all(a.dtype == np.float32 for a in arrays), "unexpected f32 attention ABI")
            source = portable(shapes)
            plans = Plans.checked(source)
            root = self.directory / name if self.directory else None
            if root:
                plans.write(root)
                if self.save_inputs:
                    np.savez(root / "inputs.npz", **{f"arg{i}": x for i, x in enumerate(arrays)})
            self.executables[shapes] = {engine: plans.compile(engine, root) for engine in self.backends}
            self.specializations[name] = {
                "shapes": shapes, "portable_version": Container.detect(source).version,
                "validation": {variant: result.report for variant, result in plans.checks.items()},
            }
        return self.executables[shapes]

    def references(self, cases):
        taps = self.partition.boundaries | {x for layer in self.graph.layers for x in layer.expanded}
        reference = self.graph.reference(taps)
        histories, traces = {}, {}
        for name, (tokens, limit) in cases.items():
            histories[name] = []

            def evaluate(step, feed, name=name):
                values = reference(feed)
                histories[name].append((feed, values))
                return values

            traces[name] = generate(self.g, tokens, limit, evaluate)
        return histories, traces

    def isolate(self, feed, expected):
        """Compare full attention graphs at identical inputs on the ORT trajectory."""
        records = []

        def evaluate(call, *arrays):
            require(call.kind == "attention" and call.layer == len(records), "unexpected attention site")
            layer = self.graph.layers[call.layer]
            query, key, value, bias = arrays
            exact("query", query, expected[layer.query])
            exact("scaled key", np.repeat(key, self.g.groups, axis=1).swapaxes(-1, -2), expected[layer.key])
            exact("expanded value", np.repeat(value, self.g.groups, axis=1), expected[layer.expanded[1]])
            exact("additive bias", bias, expected[call.inputs[3]])
            reference = expected[layer.product]
            observed = {}
            for backend, executables in self.runners(arrays).items():
                source, = executables["source"](*arrays)
                observed[backend] = {"source_vs_ort": difference(reference, source)}
                for name in VARIANTS[1:]:
                    out, = executables[name](*arrays)
                    observed[backend][name] = difference(source, out)
            records.append(observed)
            # Avoid projecting local floating-point drift into the next layer.
            return (reference,)

        output = self.partition.execute(feed, evaluate)
        require(len(records) == self.g.layers, "incomplete attention trace")
        for name in self.graph.outputs:
            exact("ORT substitution " + name, output[name], expected[name])
        return records

    def run(self, cases):
        for ids, limit in cases.values():
            require(0 < limit and len(ids) + limit - 1 <= 32768, "invalid token or context length")
        histories, baselines = self.references(cases)
        self.partition.compile(self.graph)
        reports = {}
        for name, (tokens, limit) in cases.items():
            measurements = [self.isolate(feed, ref) for feed, ref in histories[name]]
            traces, margins = {}, {}
            for backend in self.backends:
                traces[backend] = {}
                prefill = {}
                for variant in VARIANTS:
                    def step(index, feed, engine=backend, plan=variant, scores=prefill):
                        def execute(call, *arrays):
                            return self.runners(arrays)[engine][plan](*arrays)
                        state = self.partition.execute(feed, execute)
                        if index == 0:
                            scores[plan] = state["logits"][0, -1].copy()
                        return state

                    traces[backend][variant] = generate(self.g, tokens, limit, step)
                x, y = (int(prefill[plan].argmax()) for plan in ("source", "grouped"))
                if x != y:
                    margins[backend] = {"tokens": [x, y], "source": float(prefill["source"][x] - prefill["source"][y]),
                                        "grouped": float(prefill["grouped"][x] - prefill["grouped"][y])}
            reports[name] = {"official": baselines[name], "input_ids": tokens, "prefill_margins": margins,
                             "isolated": measurements, "traces": traces}
        self.partition.segments.clear()
        return reports


def summarize(report):
    """Aggregate independent site comparisons separately from propagated changes."""
    results = {key: report[key] for key in ("model_revision", "environment", "graph")}
    results["specializations"] = len(report["specializations"])
    results["cases"] = {}
    for name, case in report["cases"].items():
        item = {"official": [step["token"] for step in case["official"]],
                "question": case["question"], "prefill_source_minus_grouped": case["prefill_margins"]}
        for engine, paths in case["traces"].items():
            local = [layer[engine] for step in case["isolated"] for layer in step]
            item[engine] = {
                "same_input_calls": len(local),
                "same_input_elements": sum(x["hoist"]["elements"] for x in local),
                "changed_elements": {key: sum(x[key]["changed"] for x in local) for key in local[0]},
                "changed_calls": {key: sum(x[key]["changed"] > 0 for x in local) for key in local[0]},
                "generated_ids": {path: [step["token"] for step in steps] for path, steps in paths.items()},
                "prefill_logits_sha256": {path: steps[0]["logits_sha256"] for path, steps in paths.items()},
                "hoist_trace_hashes_match_source": paths["source"] == paths["hoist"],
            }
        results["cases"][name] = item
    return results


def experiment(args, root):
    path, tokenizer = q.load(args.cache, args.download)
    graph = Graph(onnx.load(path, load_external_data=False), q.QWEN)
    app = Attention(graph, args.backend, root, args.save_inputs)
    questions = {"primary": args.question, "diagnostic": q.SENSITIVE, "music": MUSIC}
    cases = {name: (q.encode(tokenizer, question), args.max_new_tokens if name == "primary" else 1)
             for name, question in questions.items()}
    results = app.run(cases)
    for name, question in questions.items():
        results[name]["question"] = question
    stats = app.partition.summary()
    stats["attention_sites"] = stats.pop("xla_sites")
    report = {"model_revision": q.REVISION, "environment": {**environment(), **versions(args.backend)},
              "graph": stats, "specializations": app.specializations,
              "cases": results}
    summary = summarize(report)
    for name, data in (("report", report), ("summary", summary)):
        (root / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("qwen-cache"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--out", type=Path, required=True, help="new directory for compiler and proof artifacts")
    parser.add_argument("--backend", choices=("xla", "iree", "both"), default="xla")
    parser.add_argument("--question", default=q.CAPITAL, help="primary ChatML user message")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--save-inputs", action="store_true", help="save first-layer operands per shape locally")
    args = parser.parse_args()
    try:
        require(not args.out.exists(), "choose a new --out directory")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
            root = Path(tmp) / "artifacts"
            root.mkdir()
            experiment(args, root)
            root.rename(args.out)
    except (ValueError, OSError, RuntimeError) as error:
        print(str(error), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
