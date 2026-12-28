#!/usr/bin/env python3
"""Replay exact shard reductions and a rejected floating-point counterexample.

The large calibration shapes are lowered abstractly. Only small, locally
constructed functions are compiled and executed.
"""

import argparse
from collections import Counter
import json
from math import prod

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

from check_mlir import ROOT, require
from replay_mask import execute, run_cpu
from replay_qkt import interpret
from split_reduce import checked_candidate

TYPES = {
    "sumI8": np.int8, "maxI32": np.int32, "minI32": np.int32,
    "anyI1": np.bool_, "allI1": np.bool_,
}


def lower(fn, rows, suffix, dtype):
    shapes = [jax.ShapeDtypeStruct((n, *suffix), dtype) for n in rows]
    return str(jax.jit(fn).lower(*shapes).compiler_ir(dialect="stablehlo"))


def calibration(*xs):
    return jnp.sum(jnp.concatenate(xs, axis=0), axis=0, dtype=jnp.int32)


def local_calibration(a, b, c, d):
    def total(x):
        return jnp.sum(x, axis=0, dtype=jnp.int32)

    return (total(a) + total(b)) + (total(c) + total(d))


def float_join(*xs):
    return jnp.sum(jnp.concatenate(xs, axis=0), axis=0)


def float_parts(a, b, c, d):
    return ((jnp.sum(a, axis=0) + jnp.sum(b, axis=0)) +
            (jnp.sum(c, axis=0) + jnp.sum(d, axis=0)))


def examples():
    for fn in (calibration, local_calibration):
        yield fn.__name__, lower(fn, [2**22] * 4, [128], np.int8)
    for fn in (float_join, float_parts):
        yield fn.__name__, lower(fn, [1] * 4, [1], np.float32)


def source_function(kind):
    if kind == "sumI8":
        return calibration
    operation, unit = {
        "maxI32": (lax.max, -(2**31)), "minI32": (lax.min, 2**31 - 1),
        "anyI1": (lax.bitwise_or, False), "allI1": (lax.bitwise_and, True),
    }[kind]

    def columns(*xs):
        joined = lax.concatenate(xs, 0)
        return lax.reduce(joined, jnp.array(unit, joined.dtype), operation, (0,))

    return columns


def numpy_oracle(kind, xs):
    x = np.concatenate(xs, axis=0)
    if kind == "sumI8":
        # Compare against a wider accumulator, including values near both endpoints.
        return np.asarray(x.sum(axis=0, dtype=np.int64), dtype=np.int32)
    if kind == "maxI32":
        return x.max(axis=0, initial=-(2**31))
    if kind == "minI32":
        return x.min(axis=0, initial=2**31 - 1)
    if kind == "allI1":
        return np.all(x, axis=0)
    return np.any(x, axis=0)


def exercise(kind, xs):
    fn = source_function(kind)
    rows, suffix = [x.shape[0] for x in xs], xs[0].shape[1:]
    before = lower(fn, rows, suffix, xs[0].dtype)
    report, after, _ = checked_candidate(before)
    expected = numpy_oracle(kind, xs)
    require(report["kind"] == kind and report["rows"] == rows, "unexpected source profile")
    np.testing.assert_array_equal(jax.jit(fn)(*xs), expected, strict=True)
    for text in (before, after):
        np.testing.assert_array_equal(execute(text, *xs), expected, strict=True)
    return {**report, "result": np.asarray(expected).tolist()}


def differential():
    rng = np.random.default_rng(20261228)
    counts = Counter()
    checked = 0
    for kind, dtype in TYPES.items():
        for rows, suffix in [
            ([1, 2], []), ([0, 0], [3]), ([0, 2, 1], [7]),
            ([2, 3, 1, 4], [2, 3]), ([1, 2, 2, 3, 2], [0, 3]),
            ([3, 1, 2, 1, 2], [2, 1, 3]),
        ]:
            if dtype == np.bool_:
                xs = [rng.integers(0, 2, (n, *suffix), dtype=dtype) for n in rows]
                for x in xs:
                    if x.size and suffix:
                        # Ensure both True and False survive the reduction.
                        x.reshape(x.shape[0], -1)[:, :2] = [True, False]
            else:
                info = np.iinfo(dtype)
                xs = [rng.integers(info.min, info.max, (n, *suffix), dtype=dtype, endpoint=True)
                      for n in rows]
                for x in xs:
                    if x.size and suffix:
                        x.reshape(x.shape[0], -1)[:, :2] = [info.min, info.max]
            report = exercise(kind, xs)
            require(report["merge_depth"] == (len(xs) - 1).bit_length(), "unexpected merge depth")
            counts[kind] += 1
            checked += prod(suffix)
    return {"graphs": sum(counts.values()), "profiles": dict(counts),
            "output_positions": checked, "seed": 20261228}


def float_counterexample():
    """A valid pair of f32 modules that fails the arithmetic preconditions."""
    xs = [np.array([[v]], np.float32) for v in (2**25, 1, -(2**25), 1)]
    before, after = [lower(fn, [1] * 4, [1], np.float32) for fn in (float_join, float_parts)]
    try:
        checked_candidate(before)
    except ValueError as err:
        require("Floating" in str(err), f"unexpected refusal: {err}")
    else:
        raise ValueError("floating-point addition must be refused")
    # CPU scheduling may vary. Record it separately from the reference result.
    results = {name: [float(engine(text, *xs)[0]) for text in (before, after)]
               for name, engine in (("interpreter", interpret), ("jax_cpu", run_cpu))}
    require(results["interpreter"] == [1, 0], "pinned reference schedule changed")
    return {"inputs": [int(x[0, 0]) for x in xs], "columns": ["joined", "split"], **results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="regenerate the four MLIR fixtures")
    parser.add_argument("--all", action="store_true", help="also exercise all five supported kinds")
    args = parser.parse_args()
    modules = dict(examples())
    if args.export:
        for name, text in modules.items():
            (ROOT / f"examples/mlir/reduce_{name}.mlir").write_text(text)
        return
    report, _, _ = checked_candidate(modules["calibration"], modules["local_calibration"])
    values = [np.array(x, dtype=np.int8) for x in (
        [[-128, 127, 1], [-128, 0, -1]], [[10, 20, -3]],
        [[127, -128, 7], [127, 127, 5]], [[-1, 1, 0]],
    )]
    results = {"abstract_jax_pair": report, "small_generated": exercise("sumI8", values),
               "refused_f32": float_counterexample()}
    if args.all:
        results["differential"] = differential()
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    with jax.default_device(jax.devices("cpu")[0]):
        main()
