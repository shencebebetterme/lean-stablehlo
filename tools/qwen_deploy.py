"""Bind compiled projection bytes to the ordered ONNX model, including one-byte controls."""

from collections import defaultdict
from contextlib import contextmanager
from hashlib import sha256
import json

import numpy as np
from onnx import numpy_helper

from check_mlir import ROOT, require
from minilm_graph import exact, run, session
from qwen_activation import REPEAT, compare, down, instrument, OUTPUTS
import qwen_inputs as q
from qwen_kernels import delta
from qwen_ordered import orders, ORDERED_SHA256
from qwen_weights import PROFILES, weight_name
from reciprocal_proof import byte_proof, weights_proof
from replay_qwen import generate


QUESTIONS = {"capital": q.CAPITAL, "pronounce": q.SENSITIVE, "repeat": REPEAT}


def bindings(model):
    """Map each BF16 name to its unique ordered initializer and validate the live Gather."""
    by_name = {f.name: f for f in model.graph.initializer}
    producers = {output: op for op in model.graph.node for output in op.output if output}
    tables = orders()
    result = {}
    for op in model.graph.node:
        if op.op_type != "MatMulInteger":
            continue
        name = weight_name(op)
        f, g = by_name[op.input[1]], producers[op.input[0]]
        require(name not in result and g.op_type == "Gather" and len(g.input) == 2 and
                len(g.attribute) == 1 and g.attribute[0].name == "axis" and g.attribute[0].i == -1,
                "ambiguous projection or wrong Gather axis")
        w = numpy_helper.to_array(f)
        require(w.ndim == 2 and w.dtype == np.int8 and len(f.raw_data) == w.size, "expected dense i8[K,N]")
        table = tables[w.shape[0]]
        exact("Gather order", numpy_helper.to_array(by_name[g.input[1]]), table)
        result[name] = (f, table)
    require(len(result) == len({f.name for f, _ in result.values()}) == 168, "expected 168 private matrices")
    return result


def updated(w, order, events):
    """Translate each original K coordinate once. Reject stale, duplicate or out-of-range edits."""
    after = w.copy()
    for event in events:
        i, k, j = (event[key] for key in ("input", "reordered_input", "output"))
        require(0 <= k < w.shape[0] and 0 <= j < w.shape[1] and order[k] == i,
                "invalid ordered coordinate")
        require(int(after[k, j]) == int(w[k, j]) == event["original"] and
                -127 <= event["alternate"] <= 127 and event["alternate"] != event["original"],
                "stale, duplicated or invalid coefficient")
        after[k, j] = event["alternate"]
    return after


@contextmanager
def apply(bank, events):
    grouped = defaultdict(list)
    for event in events:
        grouped[event["name"]].append(event)
    saved = {}
    try:
        for name, rows in grouped.items():
            f, order = bank[name]
            saved[name] = f.raw_data
            f.raw_data = updated(numpy_helper.to_array(f), order, rows).tobytes()
        yield
    finally:
        for name, raw in saved.items():
            bank[name][0].raw_data = raw


def digest_and_scan(bank, batches):
    """Undo the physical K order and hash exactly the compiler's output sequence."""
    digest = sha256()
    visited, unsafe = set(), 0
    inverse = {k: np.argsort(p) for k, p in orders().items()}
    for batch in batches:
        for name in batch["names"]:
            require(name not in visited and name in bank, "unexpected or duplicate compiled matrix")
            visited.add(name)
            f, _ = bank[name]
            w = numpy_helper.to_array(f)
            require(w.shape == tuple(reversed(batch["shape"][1:])), "wrong deployed dimensions")
            digest.update(w[inverse[w.shape[0]]].tobytes())
            # Same-sign sums above 128 in magnitude can clip a raw U8 x S8 adjacent pair.
            unsafe += int(np.count_nonzero(np.abs(w[::2].astype(np.int16) + w[1::2]) > 128))
    require(set(bank) == visited and unsafe == 0, "missing projection or a new pair-saturation risk")
    return digest.hexdigest()


def capture(model, tokenizer, limit, ports=None):
    """Record a clean generation and cross-check every instrumented first step."""
    logs, states = {}, {}
    runner = session(model)
    for name, prompt in QUESTIONS.items():
        ids = q.encode(tokenizer, prompt)

        def interactive(step, feed, name=name):
            result = run(runner, feed)
            if step == 0 and ports:
                states[name] = result
            return result

        history = generate(q.QWEN, ids, limit, interactive)
        seq = [s["token"] for s in history]
        logs[name] = {"input_ids": ids, "tokens": seq, "text": tokenizer.decode(seq), "trace": history}
    del runner
    if ports:
        runner = instrument(model, ports)
        for name, item in logs.items():
            feed = q.inputs(q.QWEN, item["input_ids"], q.QWEN.empty(), 0)
            observed = run(runner, feed)
            compare(states[name], observed)
            states[name] = observed
    return logs, states


def isolate(model, ports, event, logs, original, changed):
    """Feed the baseline dot plus the proved one-coordinate delta on each token."""
    i, j = event["reordered_input"], event["output"]
    require(ports.order[i] == event["input"] and event["alternate"] == event["original"] + 1 and
            int(ports.weights[i, j]) == event["original"], "wrong local intervention")
    runner = instrument(model, ports, ports.projection)
    controls = {}
    for name, before in original.items():
        after = changed[name]
        compare(before, after, (ports.source, ports.code, ports.scale, ports.zero, ports.gathered))
        old = before[ports.projection]
        want = old.copy()
        expected_delta = before[ports.gathered][..., i].astype(np.int32) - int(before[ports.zero])
        want[..., j] += expected_delta
        exact("one changed weight projected across all tokens", after[ports.projection], want)
        feed = q.inputs(q.QWEN, logs[name]["input_ids"], q.QWEN.empty(), 0)
        for state, replaced in ((before, old), (after, want)):
            actual = run(runner, {**feed, ports.projection: replaced})
            exact("untouched baseline projection", actual["before_replacement"], old)
            compare(actual, state, (*OUTPUTS, *ports.types))
        controls[name] = {"changed_i32": int(np.count_nonzero(old != want)), "elements": old.size,
                          "centered_activation": expected_delta.ravel().tolist(),
                          "logits": delta(before["logits"], after["logits"])}
    return {"coefficient": event, "prompts": controls, "controls_per_prompt": 2,
            "full_outputs_checked_per_control": len(OUTPUTS), "kernel_replay": True}


def certify(changes, root):
    first = changes["reciprocal32"][0]
    require(first["name"] == "model.layers.0.mlp.down_proj.weight" and
            (first["input"], first["reordered_input"], first["output"]) == (2921, 3415, 32),
            "changed single-coefficient witness")
    for name, proof in (("Weights", weights_proof(changes["reciprocal32"])), ("Byte", byte_proof(first))):
        require(proof == (ROOT / f"examples/reciprocal/{name}.lean").read_text(), "stale coefficient proof")
        (root / f"{name}.lean").write_text(proof)
    return first


def deploy(model, tokenizer, root, summary, changes, limit, first):
    bank = bindings(model)
    ports = down(model, 0)
    batches = json.loads((root / "compile.json").read_text())["batches"]
    results = {}
    captures = {}
    for profile in (*PROFILES, "single"):
        events = [first] if profile == "single" else changes.get(profile, [])
        with apply(bank, events):
            digest = digest_and_scan(bank, batches)
            bound = [name for name, data in summary["outputs"].items() if data["sha256"] == digest]
            if profile == "single":
                require(not bound, "the single-weight diagnostic must differ from all full profiles")
            else:
                require(bound and all(summary["outputs"][key]["profile"] == profile for key in bound),
                        "edited ONNX matrices differ from the compiled bytes")
            detailed = profile in ("direct", "single")
            logs, states = capture(model, tokenizer, limit, ports if detailed else None)
            if detailed:
                captures[profile] = states
            results[profile] = {"sha256": digest, "compiled": bound, "changes": len(events),
                                "changed_matrices": len({row["name"] for row in events}),
                                "unsafe_pairs": 0, "prompts": logs}
            print(profile, "first tokens", {key: row["tokens"][0] for key, row in logs.items()}, flush=True)
    require(sha256(model.SerializeToString()).hexdigest() == ORDERED_SHA256, "model restoration failed")
    controls = isolate(model, ports, first, results["direct"]["prompts"], captures["direct"], captures["single"])
    return {"prompts": QUESTIONS, "profiles": results, "isolation": controls}
