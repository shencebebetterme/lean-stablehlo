#!/usr/bin/env python3
"""Regenerate the checked-in MLIR examples via JAX abstract lowering."""

from pathlib import Path

import jax
from jax import lax
import numpy as np

DEST = Path(__file__).resolve().parents[1] / "examples/mlir"


def mask_before(x):
    q, k = x.shape
    return lax.transpose(lax.broadcast_in_dim(x, (4, 32, q, k), (2, 3)), (0, 2, 1, 3))


def mask_after(x):
    q, k = x.shape
    return lax.broadcast_in_dim(x, (4, q, 32, k), (1, 3))


def broadcast_cycle(x):
    return lax.transpose(lax.broadcast_in_dim(x, (2, 2, 2), (0, 1)), (1, 2, 0))


def shared_key(q, k):
    """Attention scores with one set of keys per batch, shared by all heads."""
    batch, heads, _, depth = q.shape
    keys = lax.broadcast_in_dim(k, (heads, batch, k.shape[1], depth), (1, 2, 3))
    return lax.dot_general(q, lax.transpose(keys, (1, 0, 3, 2)),
                           (((3,), (2,)), ((0, 1), (0, 1))))


def cycle_before(x):
    return lax.transpose(lax.transpose(x, (1, 2, 0)), (1, 2, 0))


def cycle_after(x):
    return x


def lower(fn, shape, dtype):
    arg = jax.ShapeDtypeStruct(shape, dtype)
    return str(jax.jit(fn).lower(arg).compiler_ir(dialect="stablehlo"))


def qkt_before(q, k):
    return lax.dot_general(q, lax.transpose(k, (0, 1, 3, 2)), (((3,), (2,)), ((0, 1), (0, 1))))


def qkt_after(q, k):
    return lax.dot_general(q, k, (((3,), (3,)), ((0, 1), (0, 1))))


def qkt_wrong(q, k):
    # Dropping the transpose without changing the contracting dimension.
    return lax.dot_general(q, k, (((3,), (2,)), ((0, 1), (0, 1))))


def swap_free_axes(x, y):
    # Both free axes have size 2. Erasing the transpose preserves the
    # result type while changing the order of the two free coordinates.
    return lax.dot_general(x, lax.transpose(y, (1, 0, 2)), (((1,), (2,)), ((), ())))


def lower_dot(fn, q_shape, k_shape, dtype=np.float32):
    args = (jax.ShapeDtypeStruct(q_shape, dtype), jax.ShapeDtypeStruct(k_shape, dtype))
    return str(jax.jit(fn).lower(*args).compiler_ir(dialect="stablehlo"))


def examples():
    yield "broadcast_cycle", lower(broadcast_cycle, (2, 2), np.int32)
    yield "shared_key", lower_dot(shared_key, (2, 16, 2048, 64), (2, 4096, 64))
    yield "swap_free_axes", lower_dot(swap_free_axes, (4, 3), (2, 2, 3))
    for func in (qkt_before, qkt_after):
        yield func.__name__, lower_dot(func, (2, 16, 2048, 64), (2, 16, 4096, 64))
    for name, func in [("qkt_wrong_before", qkt_before), ("qkt_wrong_after", qkt_wrong)]:
        yield name, lower_dot(func, (1, 2, 3, 4), (1, 2, 4, 4))
    for func in (mask_before, mask_after):
        yield func.__name__, lower(func, (4096, 4096), np.float16)
    for func in (cycle_before, cycle_after):
        yield func.__name__, lower(func, (2, 2, 2), np.int32)


if __name__ == "__main__":
    for name, text in examples():
        path = DEST / f"{name}.mlir"
        path.write_text(text)
        print(path)
