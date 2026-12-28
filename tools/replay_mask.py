#!/usr/bin/env python3
"""Execute small JAX layout rewrites and a type-correct inverse-axis error.

Use only locally constructed examples. Both execution engines consume the
actual serialized MLIR on either side of the proof gate.
"""

import json

import jax
import numpy as np

from check_mlir import extract, require
from export_examples import broadcast_cycle, lower, lower_dot, mask_before, shared_key
from fuse_broadcast import checked_candidate
from proof_gate import checked_pair
from replay_qkt import interpret


def run_cpu(text, *values):
    """Compile this exact module through the CPU client of the pinned JAX wheel."""
    device = jax.devices("cpu")[0]
    exe = device.client.compile_and_load(text, [device])
    outputs = exe.execute([jax.device_put(value, device) for value in values])
    require(len(outputs) == 1, "expected one CPU output")
    return np.asarray(outputs[0])


def execute(text, *values):
    actual = interpret(text, *values)
    np.testing.assert_array_equal(run_cpu(text, *values), actual, strict=True)
    return actual


def compare(fn, source, values, expected):
    code, report, fused, _ = checked_candidate(source)
    require(code == 0, f"rewrite was not approved: {report}")
    np.testing.assert_array_equal(jax.jit(fn)(*values), expected, strict=True)
    for text in (source, fused):
        np.testing.assert_array_equal(execute(text, *values), expected, strict=True)
    return report, fused


def mask_example():
    # Rectangular and nonuniform, with one distinct value per query/key pair.
    x = (np.arange(15, dtype=np.float16) - 7).reshape(3, 5)
    before = lower(mask_before, x.shape, x.dtype)
    expected = np.broadcast_to(x[None, :, None, :], (4, 3, 32, 5))
    report, fused = compare(mask_before, before, [x], expected)
    dims = extract(fused).steps[0]["broadcast_dimensions"]
    require(dims == [1, 3], "unexpected mask dimensions")
    return {**report, "broadcast_dimensions": dims, "distinct_source_values": int(x.size)}


def shared_key_example():
    # Small integers make all f32 products and partial sums exact.
    q = (np.arange(144, dtype=np.float32) % 7 - 3).reshape(2, 3, 4, 6)
    k = (np.arange(60, dtype=np.float32) % 5 - 2).reshape(2, 5, 6)
    before = lower_dot(shared_key, q.shape, k.shape)
    expected = np.einsum("bhmd,bnd->bhmn", q, k)
    report, fused = compare(shared_key, before, [q, k], expected)
    dims = extract(fused).plan["rhs"]["ops"][0]["broadcast_dimensions"]
    require(dims == [0, 3, 2], "unexpected shared-key dimensions")
    return {**report, "broadcast_dimensions": dims, "checked_scores": int(expected.size)}


def cycle_example():
    before = lower(broadcast_cycle, (2, 2), np.int32)
    code, report, fused, _ = checked_candidate(before)
    require(code == 0, f"failed to fuse the three-cycle: {report}")
    # Simulate a faulty proposal. Using perm[d] for each original axis
    # instead of inverse(perm)[d] also type-checks on this cube.
    wrong = fused.replace("dims = [2, 0]", "dims = [1, 2]")
    code, bad, output, proof = checked_pair(before, wrong, 0)
    require(code == 1 and output is None and proof is None, f"expected a refusal: {bad}")
    witness = bad["witness"]
    x = np.zeros((2, 2), dtype=np.int32)
    x[tuple(witness["before_input"]["index"])] = 1
    index = tuple(witness["output"]["index"])
    scores = {}
    for name, text in [("original", before), ("fused", fused), ("wrong", wrong)]:
        y = execute(text, x)
        if name != "wrong":
            np.testing.assert_array_equal(y, jax.jit(broadcast_cycle)(x), strict=True)
        scores[name] = int(y[index])
    require(scores == {"original": 1, "fused": 1, "wrong": 0}, f"bad witness replay: {scores}")
    return {"broadcast_dimensions": [2, 0], "rejected_dimensions": [1, 2],
            "witness": witness, "values_at_witness": scores}


if __name__ == "__main__":
    with jax.default_device(jax.devices("cpu")[0]):
        print(json.dumps({
            "mask": mask_example(), "shared_key": shared_key_example(),
            "three_cycle": cycle_example(),
        }, indent=2))
