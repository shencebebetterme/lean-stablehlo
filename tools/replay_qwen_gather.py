#!/usr/bin/env python3
"""Run the 168 ordered Qwen projections and their packed replacements on CPU."""

import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import onnx

from attention_cpu import versions
from check_mlir import require
from minilm_graph import exact, run, session
from qwen_gather import Suite, caution
import qwen_inputs as q
import qwen_ordered
from replay_qwen import environment, generate


def references(graph, cuts, sites, tokens, limit):
    taps = cuts.boundaries | {s.gathered for s in sites}
    oracle = graph.reference(taps)
    results = []

    def evaluate(step, feed):
        state = oracle(feed)
        for site in sites:
            x = state[site.call.inputs[0]]
            exact("ONNX activation order", state[site.gathered], np.take(x, site.indices, axis=-1))
            del state[site.gathered]
        results.append(state)
        return state

    trace = generate(graph.geometry, tokens, limit, evaluate)
    return trace, results


def stock(path, tokens, limit):
    model = onnx.load(path, load_external_data=False)
    matrices = qwen_ordered.original_weights(model)
    executor = session(model)
    return generate(q.QWEN, tokens, limit, lambda _, feed: run(executor, feed)), matrices


def ids(trace):
    return [step["token"] for step in trace]


def experiment(args, root):
    path, tokenizer = q.load(args.cache, args.download)
    tokens = q.encode(tokenizer, args.question)
    limit = args.max_new_tokens
    require(1 <= limit <= 32 and len(tokens) <= 128, "local tap budget is 128 prompt and 32 generated tokens")
    original, matrices = stock(path, tokens, limit)
    graph, sites, cuts = qwen_ordered.partition(qwen_ordered.load(path, args.ordered), q.QWEN)
    base, refs = references(graph, cuts, sites, tokens, limit)
    print("ordered ONNX", ids(base), "stock equality", original == base, flush=True)
    cuts.compile(graph)
    suite = Suite(sites, args.backend, root)
    suite.build({(1, len(tokens)), (1, 1)}, refs[0], args.save_sites)
    qwen_ordered.compare_weights(sites, suite.packed, matrices)
    audits = suite.pair_totals()
    require(audits["ordered_raw"]["unsafe_pairs"] == 0 and audits["packed_centered"]["unsafe_pairs"] == 0,
            "a signed-word partial in the pinned ordered/raw or packed/centered bank can saturate")
    topology = {"ordered_nodes": len(graph.nodes), "ort_segments": len(cuts.groups), "retained_nodes": cuts.retained,
                "eliminated_activation_gathers": len(sites), "activation_bytes_per_token": sum(len(s.indices) for s in sites),
                "source_dots": sum(len(s.widths) for s in sites), "packed_dots": len(sites),
                "precomputed_i32_sums": sum(sum(s.widths) for s in sites),
                "unique_weight_bytes": sum(w.size for site in sites for w in site.weights),
                "plans": len(suite.plans), "weight_checks": len(suite.bindings),
                "pair_checks": 3 * len(suite.audits), "stock_matrix_checks": len(matrices),
                "executables": len(suite.programs)}
    summary = {
        "revision": q.REVISION, "stock_sha256": q.FILES[q.WEIGHTS][1], "ordered_sha256": qwen_ordered.ORDERED_SHA256,
        "environment": {**environment(), **versions(args.backend)}, "graph": topology,
        "question": args.question, "prompt_tokens": len(tokens), "stock_ids": ids(original),
        "ordered_ids": ids(base), "ordered_text": tokenizer.decode(ids(base)),
        "ordered_prefill_logits_sha256": base[0]["logits_sha256"], "stock_trace_equal": original == base,
        "saturation_probe": caution(suite, refs[0]), "adjacent_pairs": audits,
        "controls": {k: {"witness": v["witness"], "pulse": v["pulse"]} for k, v in suite.pulses.items()},
        "gate_up_prefill": suite.plans[f"gate_up_1x{len(tokens)}"]["compiler"], "runs": {},
    }
    history = {"stock": original, "ordered": base}
    for engine in suite.engines:
        for mode in ("source", "packed", *suite.controls):
            name = f"{engine}_{mode}"
            result = suite.generate(graph, cuts, engine, mode, tokens, limit, refs)
            history[name] = steps = result.pop("trace")
            if mode not in suite.controls:
                require(steps == base, "changed greedy trace")
            summary["runs"][name] = {"ids": ids(steps), "text": tokenizer.decode(ids(steps)),
                                     "trace_equal": steps == base, **result}
            print(name, ids(steps), flush=True)
    report = {"summary": summary, "input_ids": tokens, "plans": suite.plans, "bindings": suite.bindings,
              "history": history, "refusals": suite.pulses, "audits": suite.audits, "stock_matrices": matrices}
    for name, data in (("report", report), ("summary", summary)):
        (root / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default=Path("qwen-cache"), type=Path)
    parser.add_argument("--download", action="store_true", help="fetch missing pinned Qwen files")
    parser.add_argument("--ordered", type=Path, help="use a local pinned qorder perm.onnx instead of rebuilding it")
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--backend", choices=("iree", "xla", "both"), default="xla")
    parser.add_argument("--save-sites", action="store_true", help="retain local operands for gate/up and both fault probes")
    parser.add_argument("--question", default=q.CAPITAL)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    args = parser.parse_args()
    try:
        require(not args.out.exists(), "choose a new --out directory")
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
