#!/usr/bin/env python3
"""Exercise the GQA cache and product gates offline on JAX, XLA and StableHLO.

Only compile locally constructed examples. The tiled programs are intentional
negative controls, executed here even though the gate refuses to emit them.
"""

import argparse
from dataclasses import dataclass
import json

import jax
from jax import lax
import numpy as np

from check_mlir import ROOT, require
from fold_gqa import checked_candidate
from gqa_score import sample
from replay_qkv import CPU, compare, interpret, lower


def repeat_heads(x, groups, tiled=False):
    b, h, m, n = x.shape
    pair = (groups, h) if tiled else (h, groups)
    expanded = lax.broadcast_in_dim(x, (b, *pair, m, n), (0, 2 if tiled else 1, 3, 4))
    return expanded.reshape(b, h * groups, m, n)


def advance(old, fresh, cursor):
    zero = np.int32(0)
    return lax.dynamic_update_slice(old, fresh, (zero, zero, cursor, zero), allow_negative_indices=False)


def cache_mlir(batch, heads, groups, capacity, width, step, plan="original"):
    def rebuild(raw, view, fresh, cursor):
        updated = advance(raw, fresh, cursor)
        return updated, repeat_heads(updated, groups)

    def update(raw, view, fresh, cursor):
        updated = advance(raw, fresh, cursor)
        block = repeat_heads(fresh, groups, plan == "tiled")
        return updated, advance(view, block, cursor)

    fn = {"original": rebuild, "incremental": update, "tiled": update}[plan]
    shapes = [(batch, heads, capacity, width), (batch, heads * groups, capacity, width),
              (batch, heads, step, width)]
    return lower(jax.jit(fn, keep_unused=True), *(jax.ShapeDtypeStruct(s, np.float32) for s in shapes),
                 jax.ShapeDtypeStruct((), np.int32))


def product_mlir(batch, heads, groups, rows, depth, columns, plan="original"):
    def dot(a, b):
        return lax.dot_general(a, b, (((a.ndim - 1,), (2,)), ((0, 1), (0, 1))))

    def repeated(x, y):
        return dot(x, repeat_heads(y, groups))

    def direct(x, y):
        if plan == "tiled":
            a = x.reshape(batch, groups, heads, rows, depth).transpose(0, 2, 1, 3, 4)
            out = dot(a, y).transpose(0, 2, 1, 3, 4)
        else:
            out = dot(x.reshape(batch, heads, groups, rows, depth), y)
        return out.reshape(batch, heads * groups, rows, columns)

    fn = {"original": repeated, "grouped": direct, "tiled": direct}[plan]
    return lower(jax.jit(fn), jax.ShapeDtypeStruct((batch, heads * groups, rows, depth), np.float32),
                 jax.ShapeDtypeStruct((batch, heads, depth, columns), np.float32))


@dataclass
class Programs:
    texts: dict
    reports: dict
    proofs: dict

    def compile(self):
        return {name: CPU(text) for name, text in self.texts.items()}

    def files(self):
        files = {name + ".mlir": text for name, text in self.texts.items()}
        files.update({name + ".lean": proof for name, proof in self.proofs.items()})
        return files


def checked_graphs(family, dimensions):
    builder, plan, theorem = {
        "cache": (cache_mlir, "incremental", "Correct"),
        "product": (product_mlir, "grouped", "SameInputs"),
    }[family]
    before = builder(*dimensions)
    code, good, after, proof = checked_candidate(before, allow_live_prefix=True, allow_same_inputs=True)
    require(code == 0 and good["theorem"] == theorem, f"expected {theorem}: {good}")
    wrong = builder(*dimensions, "tiled")
    code, bad, released, negative = checked_candidate(before, wrong)
    require(code == 1 and released is None and bad["witness"]["query_head"] == 1,
            f"expected a head-one witness: {bad}")
    return Programs({"original": before, plan: after, "tiled": wrong},
                    {plan: good, "tiled": bad}, {plan: proof, "tiled": negative})


def examples(programs, family, write):
    root = ROOT / "examples/gqa"
    if write:
        root.mkdir(exist_ok=True)
    for name, text in programs.files().items():
        path = root / f"{family}_{name}"
        if write:
            path.write_text(text)
        else:
            require(path.read_text() == text, f"stale checked-in example {path}")


def example(family, write):
    cache = family == "cache"
    dims = (2, 2, 7, 64, 64, 1) if cache else (1, 2, 7, 1, 64, 27)
    programs = checked_graphs(family, dims)
    examples(programs, family, write)
    # Realize the Lean one-hot witness in f32. A single product of ones
    # cannot suffer from rounding differences across reduction trees.
    if cache:
        raw = np.zeros((2, 2, 64, 64), np.float32)
        fresh = np.zeros((2, 2, 1, 64), np.float32)
        fresh[0, 0, 0, 0] = 1
        args = (raw, np.repeat(raw, 7, 1), fresh, np.array(0, np.int32))
    else:
        x = np.zeros((1, 14, 1, 64), np.float32)
        y = np.zeros((1, 2, 64, 27), np.float32)
        x[0, 1, 0, 0] = y[0, 0, 0, 0] = 1
        args = (x, y)
    values = {}
    for name, text in programs.texts.items():
        result = interpret(text, *args)
        compare(CPU(text)(*args), result)
        values[name] = float(result[-1][0, 1, 0, 0])
        require(values[name] == (0 if name == "tiled" else 1), f"unexpected witness: {values}")
    return values


def score(write):
    """Retain one real row and one real column in the original prefill geometry.

    The two programs read identical operands. Compare the implementations
    without requiring bit equality or a particular CPU reduction schedule.
    """
    left, right, nearest, total = sample()
    x = np.zeros((1, 14, 26, 64), np.float32)
    y = np.zeros((1, 2, 64, 26), np.float32)
    x[0, 7, 16] = left
    y[0, 1, :, 15] = right
    index = (0, 7, 16, 15)
    programs = checked_graphs("product", (1, 2, 7, 26, 64, 26))
    examples(programs, "prefill", write)
    result = {"exact": total, "nearest": f"{nearest:08x}", "index": index}
    for plan in ("original", "grouped"):
        text = programs.texts[plan]
        cpu, = CPU(text)(x, y)
        interp, = interpret(text, x, y)
        for observed in (cpu, interp):
            require(np.count_nonzero(observed) == 1 and np.isfinite(observed[index])
                    and observed[index] > 0, "expected one positive result at the measured coordinate")
        result[plan] = {"xla": f"{cpu[index].view(np.uint32):08x}",
                        "interpreter": f"{interp[index].view(np.uint32):08x}"}
    return result


def mixed_trace():
    rng = np.random.default_rng(14)
    prior = np.zeros((2, 3, 0, 5), np.float32)
    # The unused tails need not be related. This would be an invalid
    # whole-buffer rewrite even when the live prefixes are always equal.
    raw = np.full((2, 3, 8, 5), -1, np.float32)
    view = np.full((2, 12, 8, 5), -2, np.float32)
    history = []
    for step in (3, 1, 4):
        source = cache_mlir(2, 3, 4, 8, 5, step)
        cursor = prior.shape[2]
        code, _, target, _ = checked_candidate(source, cursor=cursor, allow_live_prefix=True)
        require(code == 0, "unexpected cache refusal")
        fresh = rng.standard_normal((2, 3, step, 5), dtype=np.float32)
        args = (raw, view, fresh, np.array(cursor, np.int32))
        prior = np.concatenate([prior, fresh], 2)
        live = prior.shape[2]
        logical = (prior, np.repeat(prior, 4, 1))
        for text in (source, target):
            raw, view = CPU(text)(*args)
            compare((raw, view), interpret(text, *args))
            compare((raw[:, :, :live], view[:, :, :live]), logical)
            if live < 8:
                require((view[:, :, live:] == (-1 if text == source else -2)).all(),
                        "test expected observably different unused tails")
        history.append(live)
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-examples", action="store_true")
    args = parser.parse_args()
    print(json.dumps({"query_head_1": {k: example(k, args.write_examples) for k in ("cache", "product")},
                      "live_lengths": mixed_trace(), "qwen_score": score(args.write_examples)}, indent=2))


if __name__ == "__main__":
    main()
