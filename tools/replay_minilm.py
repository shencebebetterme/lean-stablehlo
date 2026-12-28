#!/usr/bin/env python3
"""Replace MiniLM's 18 quantized Q/K/V nodes with checked XLA CPU code.

The original ONNX graph is the oracle. After each projection the next ORT
segment consumes real XLA results, including in the deliberately faulty run.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

import jax
import jaxlib
import numpy as np
import onnx
import onnxruntime as ort
import tokenizers

from check_mlir import require
from minilm_graph import Partition, run
import minilm_inputs as inputs
from replay_qkv import CPU, affine_qkv, checked_graphs, lower


def pool(hidden, mask):
    """Masked mean and L2 normalization in float64 for downstream analysis."""
    require(hidden.dtype == np.float32 and hidden.shape[:-1] == mask.shape and np.isfinite(hidden).all(),
            "expected finite float32 hidden states matching the mask")
    vectors = np.einsum("bsh,bs->bh", hidden, mask, dtype=np.float64)
    vectors /= mask.sum(axis=1, keepdims=True)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    require(np.all(norms > 0), "zero-norm sentence vector")
    return vectors / norms


def top_one(vectors, query_count):
    """Use the designated documents or leave-one-out search for external inputs."""
    queries = vectors[:query_count] if query_count else vectors
    docs = vectors[query_count:]
    result = []
    for start in range(0, len(queries), 256):
        scores = queries[start:start + 256] @ docs.T
        if not query_count:
            rows = np.arange(len(scores))
            scores[rows, rows + start] = -np.inf
        result.extend(scores.argmax(axis=1).tolist())
    return result


class Observations:
    def __init__(self, sites):
        self.sites = sites
        self.projections = hashlib.sha256()
        self.hidden = hashlib.sha256()
        self.embeddings = []
        self.changed = np.zeros((len(sites), 3), np.int64)
        self.hidden_changes = 0
        self.largest_error = 0.0

    def add(self, feed, values, reference):
        for i, site in enumerate(self.sites):
            for j, name in enumerate(site.outputs):
                a = values[name]
                require(a.dtype == np.int32 and a.shape == reference[name].shape, f"bad output {name}")
                self.projections.update(a.astype("<i4", copy=False).tobytes())
                self.changed[i, j] += np.count_nonzero(a != reference[name])
        h = values["last_hidden_state"]
        ref = reference["last_hidden_state"]
        self.hidden.update(h.astype("<f4", copy=False).tobytes())
        self.hidden_changes += np.count_nonzero(h != ref)
        self.largest_error = max(self.largest_error, float(np.max(np.abs(h - ref))))
        self.embeddings.append(pool(h, feed["attention_mask"]))

    def report(self, vectors, baseline, query_count, neighbors):
        cosines = np.sum(vectors * baseline, axis=1).clip(-1, 1)
        result = {
            "projection_i32_sha256": self.projections.hexdigest(),
            "hidden_f32_sha256": self.hidden.hexdigest(),
            "different_i32": int(self.changed.sum()), "different_hidden": int(self.hidden_changes),
            "max_hidden_abs_error": self.largest_error,
            "embedding_cosine_mean": float(cosines.mean()), "embedding_cosine_min": float(cosines.min()),
        }
        if self.changed.any():
            result["different_i32_by_layer_qkv"] = self.changed.tolist()
        if len(vectors) > 1:
            observed = top_one(vectors, query_count)
            result["top1_changes"] = sum(a != b for a, b in zip(observed, neighbors, strict=True))
            if query_count:
                result["top1_doc_indices"] = observed
        return result


def compile_graphs(example, freeze):
    if freeze:
        u, z, *weights = example

        def fixed(activation, zero):
            return affine_qkv(activation, zero, *weights)

        before = lower(jax.jit(fixed), u, z)
    else:
        before = lower(jax.jit(affine_qkv), *example)
    graphs, gates, certificates = checked_graphs(before, "qkv")
    require(gates["fused"]["theorem"] == "CorrectAffine", "missing exact affine projection proof")
    cpus = {name: CPU(text) for name, text in graphs.items()}
    artifacts = {name + ".lean": proof for name, proof in certificates.items()}
    report = {"proof_gate": gates, "compiled": {}}
    for name, cpu in cpus.items():
        hlo = cpu.hlo()
        stem = name + (".weights" if freeze else "")
        artifacts[stem + ".mlir"] = graphs[name]
        artifacts[stem + ".hlo"] = hlo.rstrip() + "\n"
        report["compiled"][name] = {
            "stablehlo_dot_general": graphs[name].count("stablehlo.dot_general"),
            "xla_s32_dot_shapes": re.findall(r"= s32\[([^\]]+)\](?:\{[^}]*\})? dot\(", hlo),
            "xla_concatenates": hlo.count(" concatenate("),
            "xla_reduces": hlo.count(" reduce("),
            "xla_dot_rhs_constants": len(re.findall(r" dot\([^,\n]+, %constant", hlo)),
        }
    return cpus, artifacts, report


def build(partition, ref, args):
    """Use one reusable module or specialize and check all six independently."""
    programs, artifacts, modules = [], {}, []
    sites = partition.sites if args.freeze else partition.sites[:1]
    for i, site in enumerate(sites):
        cpus, files, module = compile_graphs(site.args(ref), args.freeze)
        programs.append(cpus)
        prefix = f"layer{i}." if args.freeze else ""
        artifacts.update({prefix + k: data for k, data in files.items()})
        modules.append(module)
    report = {"frozen_weights": args.freeze, "modules": modules}
    if args.benchmark:
        example = sites[0].args(ref)
        report["first_layer_timing"] = benchmark(
            programs[0], example[:2] if args.freeze else example, args.benchmark,
        )
    return programs, artifacts, report


def benchmark(cpus, args, repeats):
    """Alternate order. Inputs stay on the device, outputs are synchronized."""
    selected = ("original", "fused")
    buffers = [jax.device_put(a, cpus["original"].device) for a in args]
    jax.block_until_ready(buffers)
    samples = {k: [] for k in selected}
    warmup = 5
    for i in range(warmup + repeats):
        for key in (selected if i % 2 == 0 else selected[::-1]):
            start = time.perf_counter_ns()
            jax.block_until_ready(cpus[key].executable.execute(buffers))
            elapsed = (time.perf_counter_ns() - start) / 1e6
            if i >= warmup:
                samples[key].append(elapsed)
    return {"repeats": repeats, "warmup": warmup,
            "affinity_cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "milliseconds": {k: {"median": float(np.median(v)), "p95": float(np.percentile(v, 95))}
                             for k, v in samples.items()}}


def evaluate(args, partition, feed, query_count):
    rows, sequence = feed["input_ids"].shape
    batch = 16 if args.full_inputs or args.banking77 else rows
    count = (rows + batch - 1) // batch
    batches = inputs.batches(feed, batch)
    first = next(batches)
    ref = partition.reference(first)
    oracle_count = partition.check_integers(ref)
    site = partition.sites[0]
    sample = site.sample(ref)
    if args.sample:
        inputs.check_sample(args.sample, sample)
    programs, artifacts, report = build(partition, ref, args)
    stats = {name: Observations(partition.sites) for name in ("reference", *programs[0])}
    for i in range(count):
        if i == 0:
            current = first
        else:
            current = next(batches)
            ref = partition.reference(current)
        stats["reference"].add(current, ref, ref)
        for name in programs[0]:
            def project(layer, values, variant=name):
                if args.freeze:
                    return programs[layer][variant](*values[:2])
                return programs[0][variant](*values)

            result = partition.execute(current, project, None if name == "swapped" else ref)
            stats[name].add(current, result, ref)
            del result
        if count > 1 and ((i + 1) % 10 == 0 or i + 1 == count):
            print(f"verified {i + 1}/{count} batches", file=sys.stderr, flush=True)
    if args.expected_hidden_sha256:
        require(stats["reference"].hidden.hexdigest() == args.expected_hidden_sha256,
                "the original ONNX result differs from the supplied digest")
    vectors = {key: np.concatenate(st.embeddings)[:rows] for key, st in stats.items()}
    baseline = vectors["reference"]
    neighbors = top_one(baseline, query_count) if rows > 1 else []
    report["results"] = {k: v.report(vectors[k], baseline, query_count, neighbors)
                         for k, v in stats.items()}
    for name in ("original", "fused"):
        for digest in ("hidden_f32_sha256", "projection_i32_sha256"):
            require(report["results"][name][digest] == report["results"]["reference"][digest],
                    f"{name} failed the aggregate {digest} check")
    hidden_elements = count * batch * sequence * sample["a"].shape[-1]
    report["workload"] = {
        "input_rows": rows, "batch": batch, "sequence": sequence, "batches": count,
        "padded_rows": count * batch - rows, "nonpad_tokens": int(feed["attention_mask"].sum()),
        "input_sha256": {k: inputs.sha(v.astype("<i8", copy=False).tobytes()) for k, v in feed.items()},
        "search_mode": "queries_to_documents" if query_count else "leave_one_out",
        "search_queries": query_count or (rows if rows > 1 else 0),
        "ort_nodes": partition.manifest["nodes"],
        "ort_segments": [s["nodes"] for s in partition.manifest["segments"]],
        "replaced_nodes": len(partition.sites) * 3,
        "projection_i32_per_variant": hidden_elements * len(partition.sites) * 3,
        "hidden_f32_per_variant": hidden_elements,
        "boundary_tensors_checked_per_batch": len(ref),
        "first_batch_numpy_int64_checks": oracle_count,
    }
    report["first_query"] = {
        "name": str(sample["node"]), "activation_zero": int(sample["a_zero"]),
        "activation_u8_sha256": inputs.sha(sample["a"].tobytes()),
        "weight_i8_sha256": inputs.sha(sample["b"].tobytes()),
        "output_i32_sha256": inputs.sha(sample["expected"].astype("<i4", copy=False).tobytes()),
        "external_sample_verified": args.sample is not None,
    }
    artifacts["partition.json"] = json.dumps(partition.manifest, indent=2) + "\n"
    return report, artifacts, vectors


def intent_trial(original, training, intents, vectors, test_labels):
    """Keep the index fixed. Only held-out query embeddings vary by rewrite."""
    inputs.validate(training)
    require(len(training["input_ids"]) == len(intents) and set(intents) == set(test_labels),
            "intent labels do not cover the train and test sets")
    categories = sorted(set(intents))
    ids = {name: i for i, name in enumerate(categories)}
    sums = np.zeros((len(ids), vectors["reference"].shape[1]), dtype=np.float64)
    for i, batch in enumerate(inputs.batches(training, 16)):
        hidden = run(original, batch)["last_hidden_state"]
        rows = pool(hidden, batch["attention_mask"])
        # The last training batch can contain padding. Do not count repeated rows.
        for j, label in enumerate(intents[16 * i:16 * (i + 1)]):
            sums[ids[label]] += rows[j]
        if (i + 1) % 100 == 0:
            print(f"indexed {(i + 1) * 16} training examples", file=sys.stderr, flush=True)
    norms = np.linalg.norm(sums, axis=1, keepdims=True)
    require(np.all(norms > 0), "empty intent centroid")
    index = sums / norms
    truth = np.array([ids[name] for name in test_labels])
    predictions = {k: (v @ index.T).argmax(axis=1) for k, v in vectors.items()}
    return {
        "method": "cosine_to_normalized_training_centroids",
        "classes": len(categories), "training_rows": len(intents), "test_rows": len(truth),
        "predictions": {k: {
            "correct": int(np.count_nonzero(p == truth)),
            "accuracy": float(np.mean(p == truth)),
            "changed_from_reference": int(np.count_nonzero(p != predictions["reference"])),
        } for k, p in predictions.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("minilm-cache"),
                        help="directory containing onnx/ and optionally tokenizer.json")
    parser.add_argument("--download", action="store_true", help="download missing pinned model assets")
    parser.add_argument("--out", type=Path, required=True, help="new directory for HLO, MLIR, proofs and results")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--inputs", type=Path, help="int64 token, mask and type NPZ for one batch")
    source.add_argument("--full-inputs", type=Path, help="NPZ split into 16 rows, repeating the final row")
    source.add_argument("--banking77", action="store_true", help="use pinned BANKING77 test and training splits")
    parser.add_argument("--freeze", action="store_true",
                        help="compile six constant-weight modules and save local MLIR containing weights")
    parser.add_argument("--sample", type=Path, help="check an independent NPZ for layer 0, query")
    parser.add_argument("--expected-hidden-sha256", help="expected hash of padded ORT f32 outputs")
    parser.add_argument("--save-embeddings", action="store_true", help="save sentence vectors locally")
    parser.add_argument("--benchmark", type=int, default=0, metavar="N",
                        help="time the two correct first-layer XLA programs for N warm runs")
    args = parser.parse_args()
    require(not args.out.exists(), f"{args.out} already exists, choose a new output directory")
    require(args.benchmark >= 0, "expected a nonnegative repeat count")
    if args.expected_hidden_sha256 is not None:
        require(re.fullmatch("[0-9a-f]{64}", args.expected_hidden_sha256),
                "expected 64 lowercase hex digits for the hidden-state SHA-256")
    path = args.inputs or args.full_inputs
    if args.banking77:
        feed, labels = inputs.banking(args.cache, args.download, inputs.TEST)
        query_count = 0
    elif path:
        feed, query_count = inputs.load(path), 0
    else:
        feed, query_count = inputs.search(args.cache, args.download)
    inputs.validate(feed)
    model = onnx.load_model_from_string(inputs.fetch(args.cache, inputs.WEIGHTS, args.download))
    partition = Partition(model)
    report, artifacts, vectors = evaluate(args, partition, feed, query_count)
    if args.banking77:
        training, intents = inputs.banking(args.cache, args.download, inputs.TRAIN)
        report["intent"] = intent_trial(partition.original, training, intents, vectors, labels)
        report["dataset"] = {
            "repository": inputs.BANK_REPO, "revision": inputs.BANK_REVISION,
            "sha256": {k: v[1] for k, v in inputs.BANK_FILES.items()},
        }
    report["model"] = {
        "repository": inputs.REPO, "revision": inputs.REVISION,
        "sha256": {k: v[1] for k, v in inputs.FILES.items() if not path or k == inputs.WEIGHTS},
    }
    report["versions"] = {lib.__name__: lib.__version__ for lib in (jax, jaxlib, np, onnx, ort, tokenizers)}
    text = json.dumps(report, sort_keys=True, indent=2, allow_nan=False)
    args.out.mkdir(parents=True)
    for filename, data in artifacts.items():
        (args.out / filename).write_text(data)
    if args.save_embeddings:
        np.savez_compressed(args.out / "embeddings.npz", **vectors)
    (args.out / "report.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
