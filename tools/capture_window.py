#!/usr/bin/env python3
"""Lower two JAX programs, then execute the exact MLIR with XLA CPU and the interpreter."""

import argparse
import json
import os
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"

import jax
from jax import lax
from jax.interpreters.mlir import make_ir_context
import jaxlib
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import stablehlo
import numpy as np

from check_window import certificate, minimum, parse, read_input, replay
from window_ir import recognize


def lower(size, patch, view, wrap=None):
    """Scalar starts are dynamic signed i32 arguments on both sides."""
    def window(original, block, u, v, s, t):
        if wrap is None:
            cache = lax.dynamic_update_slice(original, block, (u, v))
            return cache, lax.dynamic_slice(cache, (s, t), view)

        def lower_start(i, n, keep):
            if keep:
                i = lax.select(i < 0, i + n, i)
            # Never pass a negative argument to a no-negative-index JAX operation.
            return lax.max(i, np.int32(0))

        a, b, c, d = (lower_start(i, n, keep) for i, n, keep in
                      zip((u, v, s, t), size * 2, wrap, strict=True))
        cache = lax.dynamic_update_slice(original.T, block.T, (b, a), allow_negative_indices=False)
        result = lax.dynamic_slice(cache, (d, c), view[::-1], allow_negative_indices=False)
        return cache.T, result.T

    args = [jax.ShapeDtypeStruct(sh, np.int32) for sh in (size, patch, (), (), (), ())]
    return str(jax.jit(window).lower(*args).compiler_ir("stablehlo"))


def compile_cpu(module):
    # Use exactly the same serialization we record, including the target graph.
    device = jax.devices("cpu")[0]
    exe = device.client.compile_and_load(module, [device])

    def execute(*args):
        outputs = exe.execute([jax.device_put(value, device) for value in args])
        return tuple(np.asarray(x) for x in outputs)
    return execute


def interpret(module, *args):
    with make_ir_context(), ir.Location.unknown():
        mod = ir.Module.parse(module)
        if not mod.operation.verify():
            raise ValueError("invalid MLIR")
        inputs = [ir.DenseElementsAttr.get(x) for x in args]
        return tuple(np.array(x) for x in stablehlo.eval_module(mod, inputs))


def observe(module, original, patch, starts):
    cpu = compile_cpu(module)
    scalars = [np.array(i, np.int32) for i in starts]

    def run(x, y):
        got = cpu(x, y, *scalars)
        reference = interpret(module, x, y, *scalars)
        for a, b in zip(got, reference, strict=True):
            np.testing.assert_array_equal(a, b, strict=True)
        cache, view = got
        return dict(cache=cache.tolist(), view=view.tolist())

    ids = np.arange(original.size + patch.size, dtype=np.int32)
    return dict(stablehlo=module, words=run(original, patch),
                probe=run(ids[:original.size].reshape(original.shape),
                          ids[original.size:].reshape(patch.shape)))


def capture(original, patch, view, starts, intervals, wrap):
    original, patch = np.array(original, np.int32), np.array(patch, np.int32)
    shapes = original.shape, patch.shape, tuple(view)
    source, target = lower(*shapes), lower(*shapes, wrap)
    if recognize(source, target, *shapes) != tuple(wrap):
        raise ValueError("unexpected lowered sign handling")
    return dict(format="jax-window-v1", backend="cpu", jax=jax.__version__, jaxlib=jaxlib.__version__,
                intervals=intervals, starts=starts, original=original.tolist(), patch=patch.tolist(),
                source=observe(source, original, patch, starts),
                target=observe(target, original, patch, starts))


def examples():
    # The same three values repeat at the edges. Both writes change six cells in the middle.
    data = dict(
        original=[[3, 9, 11, -9, 30], [1, 2, 0, 0, 0], [5, 7, -7, 9, 5], [8, 0, 11, -9, 30]],
        patch=[[11, -9, 30]] * 3, view=(3, 2), starts=[-1, 7, 1, -1],
        intervals=[[-4, 0], [0, 7], [-4, 4], [-6, 5]])
    yield "wrapped", capture(**data, wrap=(True,) * 4)
    # A full-height write, two nonnegative axes and one always clamped at zero.
    yield "saturated", capture(
        original=[[1, -2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12], [13, 14, 15]],
        patch=[[-(2**31), 2**31 - 1], [91, 92], [81, 82], [71, 72], [61, 62]],
        view=(1, 2), starts=[-2, 8, -8, 4],
        intervals=[[-6, 5], [0, 8], [-9, -5], [0, 5]], wrap=(False,) * 4)
    # An actual CPU execution of a faulty specialization. Same payloads and starts.
    yield "omitted", capture(**data, wrap=(False, True, True, True))


def specialize(path, out):
    """Regenerate both programs from validated numeric inputs. Never execute supplied text."""
    raw = read_input(path)
    verdict, original_proof = certificate(raw)
    if verdict.get("error") == "observation_mismatch":
        raise ValueError("inconsistent observation")
    replay(original_proof)
    obj, shapes, wrap = parse(raw)
    keep = minimum(shapes, obj["intervals"])
    new = capture(obj["original"], obj["patch"], shapes[2], obj["starts"], obj["intervals"], keep)
    if new["source"] != obj["source"]:
        raise ValueError("source recapture mismatch")
    data = (json.dumps(new, indent=2) + "\n").encode()
    report, proof = certificate(data)
    if not report["accepted"] or report["wrap"] != keep:
        raise ValueError("specialization failed")
    replay(proof)
    for name, content in (("specialized.json", data), ("specialized.lean", proof)):
        with (out / name).open("xb") as f:
            f.write(content)
    print(json.dumps(dict(before=wrap, after=keep, accepted=True, start_tuples=report["start_tuples"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--specialize", type=Path, metavar="INPUT",
                        help="recompile a checked recording with the fewest signed corrections")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error("expected an empty output directory")
    if args.specialize is not None:
        try:
            specialize(args.specialize, out)
        except (ValueError, RecursionError, OSError) as exc:
            parser.error(str(exc))
        return
    for name, data in examples():
        path = out / f"{name}.json"
        with path.open("x", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
        print(path)


if __name__ == "__main__":
    main()
