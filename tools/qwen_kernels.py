"""Execute checked GQA programs on CPU and feed their live results back to ORT."""

import hashlib
import json

import numpy as np

from check_mlir import require
from minilm_graph import exact
from replay_gqa import checked_graphs


def digest(x):
    return hashlib.sha256(x.tobytes(order="C")).hexdigest()


def bits(x):
    return x.view(np.uint32)


def delta(x, y):
    require(x.dtype == y.dtype == np.float32 and x.shape == y.shape, "invalid f32 comparison")
    return {"elements": x.size, "bits_changed": int(np.count_nonzero(bits(x) != bits(y))),
            "max_abs": float(np.abs(x - y).max())}


class Kernels:
    """Lower and check each static specialization once. Compile the exact texts."""

    def __init__(self, geometry, directory=None):
        self.geometry = geometry
        self.directory = directory
        self.compiled = {}
        self.reports = {}

    def build(self, family, dims):
        name = family + "_" + "_".join(map(str, dims))
        if name not in self.compiled:
            programs = checked_graphs(family, dims)
            compiled = programs.compile()
            if self.directory:
                root = self.directory / name
                root.mkdir()
                for file, text in programs.files().items():
                    (root / file).write_text(text)
                for plan, executable in compiled.items():
                    (root / f"{plan}.hlo").write_text(executable.hlo())
                (root / "proofs.json").write_text(json.dumps(programs.reports, indent=2) + "\n")
            self.compiled[name] = compiled
            self.reports[name] = {k: v["theorem"] for k, v in programs.reports.items()}
        return self.compiled[name]

    def cache(self, capacity, step, plan):
        g = self.geometry
        require(0 < step <= capacity <= 2147483647, "invalid static cache shape")
        return self.build("cache", (2, g.kv, g.groups, capacity, g.width, step))[plan]

    def product(self, call, x, y, plan):
        g = self.geometry
        require(x.ndim == y.ndim == 4 and x.dtype == y.dtype == np.float32, "expected f32 matrices")
        batch, h, rows, depth = x.shape
        columns = y.shape[3]
        require(batch == 1 and h == g.heads and y.shape == (batch, g.kv, depth, columns)
                and ((call.kind == "qk" and depth == g.width) or (call.kind == "pv" and columns == g.width)),
                "invalid compact attention operands")
        executable = self.build("product", (batch, g.kv, g.groups, rows, depth, columns))[plan]
        output, = executable(x, y)
        require(output.shape == (batch, h, rows, columns) and output.dtype == np.float32,
                "unexpected compiled product type")
        return output


class Cache:
    """Store K and V in lanes 0 and 1. Never expose uninitialized tails to ORT."""

    def __init__(self, kernels, capacity, plan):
        self.kernels = kernels
        self.capacity = capacity
        self.plan = plan
        self.live = 0
        g = kernels.geometry
        # The input ABI is functional, so all layers can share these empty arrays.
        raw = np.full((2, g.kv, capacity, g.width), -1, np.float32)
        view = np.full((2, g.heads, capacity, g.width), -2, np.float32)
        self.state = [(raw, view)] * g.layers

    def expand(self, x):
        n = self.kernels.geometry.groups
        return np.tile(x, (1, n, 1, 1)) if self.plan == "tiled" else np.repeat(x, n, axis=1)

    def execute(self, partition, feed):
        g = self.kernels.geometry
        step = feed["input_ids"].shape[1]
        end = self.live + step
        require(end <= self.capacity, "cache overflow would silently clamp the cursor")
        executable = self.kernels.cache(self.capacity, step, self.plan)
        pending = []
        cursor = np.array(self.live, np.int32)

        def update(call, key, value):
            i = len(pending)
            require(call.kind == "cache" and call.layer == i, "unexpected cache call")
            require(key.shape == value.shape == (1, g.kv, step, g.width)
                    and key.dtype == value.dtype == np.float32, "invalid fresh KV")
            raw, view = self.state[i]
            past = np.concatenate([feed[f"past_key_values.{i}.{port}"] for port in ("key", "value")])
            exact("compact prefix", raw[:, :, :self.live], past)
            exact("expanded prefix", view[:, :, :self.live], self.expand(past))
            fresh = np.concatenate([key, value])
            raw, view = executable(raw, view, fresh, cursor)
            pending.append((raw, view))
            compact, expanded = raw[:, :, :end], view[:, :, :end]
            exact("KV append", compact, np.concatenate([past, fresh], axis=2))
            exact("KV head routing", expanded, self.expand(compact))
            return compact[:1], compact[1:], expanded[:1], expanded[1:]

        result = partition.execute(feed, update)
        require(len(pending) == g.layers, "incomplete cache transition")
        self.state, self.live = pending, end
        return result


def logit_summary(logits):
    scores = logits[0, -1]
    require(np.isfinite(logits).all(), "unexpected non-finite logits")
    token = int(scores.argmax())
    return {"token": token, "logit": float(scores[token]), "logits_sha256": digest(logits)}


def first_difference(x, y, a, b, groups):
    """Locate a product element with identical ordered inputs and unequal output bits."""
    batch, head, row, col = (int(i) for i in np.argwhere(bits(a) != bits(b))[0])
    index = (batch, head, row, col)
    return {"output": list(index), "kv_head": head // groups,
            "left_sha256": digest(x[batch, head, row]), "right_sha256": digest(y[batch, head // groups, :, col]),
            "original_bits": f"{bits(a)[index]:08x}", "grouped_bits": f"{bits(b)[index]:08x}"}


def isolate_products(partition, feed, reference, kernels):
    """Evaluate both dots on identical ORT operands, without propagating rounding drift.

    Inject the original ORT output after measuring each pair. This additionally
    checks the compact graph adapter independently of either XLA dot backend.
    """
    results = []
    witness = None
    g = kernels.geometry

    def evaluate(call, x, y):
        nonlocal witness
        exact("same left operand", x, reference[call.inputs[0]])
        repeated = np.repeat(y, g.groups, axis=1)
        if call.kind == "qk":
            exact("same scaled key", repeated, reference[call.inputs[1]])
        else:
            exact("same expanded value", repeated,
                  reference[f"/model/layers.{call.layer}/self_attn/Reshape_6_output_0"])
        a = kernels.product(call, x, y, "original")
        b = kernels.product(call, x, y, "grouped")
        official = reference[call.outputs[0]]
        observed = delta(a, b)
        results.append({"kind": call.kind, "layer": call.layer, "xla": observed,
                        "original_vs_ort": delta(a, official), "grouped_vs_ort": delta(b, official)})
        if witness is None and observed["bits_changed"]:
            witness = {"kind": call.kind, "layer": call.layer, **first_difference(x, y, a, b, g.groups)}
        return (official,)

    output = partition.execute(feed, evaluate)
    for name in ["logits", *g.ports("present")]:
        exact("ORT substitution " + name, output[name], reference[name])
    return {"first_difference": witness, "sites": results}
