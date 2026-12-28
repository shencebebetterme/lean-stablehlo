#!/usr/bin/env python3
"""Run a compiled pair census and isolate one i16 clipping event in Qwen2.5.

This is a diagnostic. It deliberately executes refused banks, then compares
them with a policy that only uses banks accepted by the all-input guard.
The full model and the compiler implementations are empirical checks.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

from attention_cpu import versions
from check_mlir import require
from minilm_graph import exact
from pair_intervention import INDEX, TARGET, isolate
from qwen_census import Suite, ports
import qwen_inputs as q
from qwen_kernels import delta
import qwen_ordered
from replay_qwen import environment, generate
from replay_qwen_gather import ids, references


def execute(suite, graph, cuts, engine, tokens, limit, mode, target, refs):
    """Every projection runs on live inputs. The oracle supplies only comparisons."""
    require(mode in ("wide", "packed", "auto", "isolated"), "unknown path")
    stats = {"checked_tensors": 0, "projection_elements": 0}
    history = sha256()
    isolated = None

    def step(i, feed):
        nonlocal isolated

        def project(call, x, z):
            banks = suite.banks[call]
            site = suite.sites[call]
            require(x.shape == (1, len(tokens) if i == 0 else 1, len(site.indices)) and x.dtype == np.uint8
                    and z.shape == () and z.dtype == np.uint8, "wrong activation ABI")
            path = mode
            if mode == "isolated":
                path = "packed" if i == 0 and call == target else "wide"
            if mode == "auto":
                path = banks.choose("auto")
                require(path and banks.audits[path]["native_accepted"], "unsafe automatic choice")
            program = suite.programs[call.kind, x.shape[1]].runs[engine][path]
            params = banks.parameters("packed" if path == "wide" else path)
            result = program(x, z, *params)
            for y, width in zip(result, site.widths, strict=True):
                require(y.shape == (*x.shape[:2], width) and y.dtype == np.int32, "wrong result ABI")
                history.update(y.tobytes())
                stats["projection_elements"] += y.size
            return result

        state = cuts.execute(feed, project)
        if mode in ("wide", "auto"):
            for name in cuts.boundaries:
                exact(f"{engine} {mode} step {i} {name}", state[name], refs[i][name])
                stats["checked_tensors"] += 1
        if i == 0:
            if mode == "isolated":
                for name in target.inputs:
                    exact("unchanged inputs to the isolated kernel", state[name], refs[0][name])
                isolated = state
            logits = state["logits"]
            ref = refs[0]["logits"]
            stats["prefill_logits"] = delta(logits, ref)
            before, after = int(ref[0, -1].argmax()), int(logits[0, -1].argmax())
            if before != after:
                stats["old_minus_new_logit"] = [float(array[0, -1, before] - array[0, -1, after])
                                                for array in (ref, logits)]
        return state

    trace = generate(graph.geometry, tokens, limit, step)
    return trace, {**stats, "projection_sha256": history.hexdigest()}, isolated


def save_site(suite, target, state, root):
    site = suite.sites[target]
    x, z = (state[n] for n in target.inputs)
    plan = suite.programs[target.kind, x.shape[1]].plan
    dest = root / "layer7"
    dest.mkdir()
    (dest / "source.stablehlo").write_bytes(plan.before)
    np.savez(dest / "weights.npz", **{f"w{i}": w for i, w in enumerate(site.weights)})
    np.savez(dest / "inputs.npz", activation=x, zero=z)


def generation(args, root, suite, graph, cuts, tokenizer):
    target = next(call for call in suite.sites if (call.layer, call.kind) == TARGET)
    prompts = [(q.SENSITIVE, 1), (q.CAPITAL, args.max_new_tokens)]
    suite.frames({1, *(len(q.encode(tokenizer, text)) for text, _ in prompts)})
    cuts.compile(graph)
    records, history = [], []
    for text, limit in prompts:
        tokens = q.encode(tokenizer, text)
        ref, states = references(graph, cuts, list(suite.sites.values()), tokens, limit)
        info = {"question": text, "prompt_tokens": len(tokens), "ordered_ids": ids(ref), "runs": {}}
        traces = {"input_ids": tokens, "ordered": ref}
        modes = ["wide", "auto", "packed"]
        if text == q.SENSITIVE:
            modes.append("isolated")
            if args.save_sites:
                save_site(suite, target, states[0], root)
        control = None
        for engine in suite.engines:
            for mode in modes:
                trace, report, state = execute(suite, graph, cuts, engine, tokens, limit, mode, target, states)
                label = f"{engine}_{mode}"
                traces[label] = trace
                if mode in ("wide", "auto"):
                    require(trace == ref, "greedy decisions, logits or cache changed")
                if mode == "isolated":
                    if control is None:
                        feed = q.inputs(q.QWEN, tokens, q.QWEN.empty(), 0)
                        info["witness"] = isolate(graph, feed, states[0], state, target, suite.banks[target],
                                                  root, prove_bytes=args.prove_bytes)
                        control = {name: state[name] for name in [*graph.outputs, *target.outputs]}
                    else:
                        for key, tensor in control.items():
                            exact("second backend isolated result", state[key], tensor)
                    require(int(state[target.outputs[0]][INDEX]) == info["witness"]["narrow"],
                            "isolated scalar differs")
                first = next((i for i, (a, b) in enumerate(zip(ids(trace), ids(ref))) if a != b), None)
                report.update(ids=ids(trace), text=tokenizer.decode(ids(trace)), trace_equal=trace == ref,
                              first_token_difference=None if first is None else first + 1)
                info["runs"][label] = report
                first_run = f"{suite.engines[0]}_{mode}"
                require(trace == traces[first_run] and report == info["runs"][first_run],
                        "compiled generation backends disagree")
                print(text, label, ids(trace), repr(report["text"]), flush=True)
        history.append(traces)
        records.append(info)
    return records, history


def experiment(args, root):
    path, tokenizer = q.load(args.cache, args.download)
    order, expected = ports(path)
    graph, sites, cuts = qwen_ordered.partition(qwen_ordered.load(path, args.ordered), q.QWEN)
    suite = Suite(sites, root, args.backend)
    result = suite.census(order, expected, args.reference)
    summary = {"revision": q.REVISION, "stock_sha256": q.FILES[q.WEIGHTS][1],
               "ordered_sha256": qwen_ordered.ORDERED_SHA256,
               "environment": {**environment(), **versions(args.backend)}, "census": result}
    history = []
    print("physical probes", result["selection"], flush=True)
    for engine, run in result["engines"].items():
        print(engine, run["output_elements"], "i32 outputs,", run["affected_columns"], "affected columns,",
              run["unsafe_pairs"]["packed"], "unsafe pairs", flush=True)
    if not args.census_only:
        summary["prompts"], history = generation(args, root, suite, graph, cuts, tokenizer)
    summary["templates"] = len(suite.artifacts)
    summary["executables"] = sum(len(v["compiler"]) for v in suite.artifacts.values())
    summary["native_weight_checks"] = suite.weight_checks
    summary["graph"] = {"segments": len(cuts.groups), "retained_nodes": cuts.retained,
                        "boundaries": len(cuts.boundaries)}
    report = {"summary": summary, "programs": suite.artifacts, "bindings": suite.bindings, "history": history}
    for name, data in (("report", report), ("summary", summary)):
        (root / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default=Path("qwen-cache"), type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--ordered", type=Path, help="supply pinned perm.onnx instead of rebuilding it")
    parser.add_argument("--reference", type=Path, help="compare lean-quantization census streams and captures")
    parser.add_argument("--backend", choices=("xla", "iree", "both"), default="xla")
    parser.add_argument("--census-only", action="store_true", help="stop after the compiled 168-projection audit")
    parser.add_argument("--max-new-tokens", type=int, default=8, help="limit for the capital prompt")
    parser.add_argument("--save-sites", action="store_true", help="retain layer 7 inputs and weights locally")
    parser.add_argument("--prove-bytes", action="store_true", help="also prove the event from all 896 local operands")
    parser.add_argument("--out", type=Path, required=True, help="new diagnostic artifact directory")
    args = parser.parse_args()
    try:
        require(1 <= args.max_new_tokens <= 32, "expected 1 to 32 tokens")
        require(not (args.census_only and (args.save_sites or args.prove_bytes)), "site options need generation")
        require(not args.out.exists(), "choose a new --out directory")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
            root = Path(tmp) / "diagnostic"
            root.mkdir()
            experiment(args, root)
            root.rename(args.out)
    except (ValueError, OSError) as error:
        print(str(error), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
