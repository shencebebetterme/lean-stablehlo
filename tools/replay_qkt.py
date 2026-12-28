#!/usr/bin/env python3
"""Run the Q Kᵀ rewrite and its same-shape failure in the StableHLO interpreter.

Only small, exactly representable values are used for the numerical experiment.
The large checked-in pair is analyzed as shape metadata alone.
"""

import json
import subprocess

import jax
from jax.interpreters.mlir import make_ir_context
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import stablehlo
import numpy as np

from check_mlir import CHECKER, ROOT, request
from export_examples import lower_dot, qkt_before, qkt_after, qkt_wrong


def interpret(module, *arrays):
    with make_ir_context(), ir.Location.unknown():
        mod = ir.Module.parse(module)
        if not mod.operation.verify():
            raise ValueError("MLIR verifier rejected the module")
        inputs = [ir.DenseElementsAttr.get(array) for array in arrays]
        return np.array(stablehlo.eval_module(mod, inputs)[0])


def validate(before, after, expected):
    data = request(before, after)
    proc = subprocess.run(
        [CHECKER, "--limit", "0", "-"], input=json.dumps(data), text=True,
        timeout=20, capture_output=True,
    )
    result = json.loads(proc.stdout)
    if proc.returncode != expected or result["status"] != ["same_inputs", "operand_mismatch"][expected]:
        raise ValueError(f"unexpected Lean result: {result}")
    return result


def main():
    folder = ROOT / "examples/mlir"
    large = validate((folder / "qkt_before.mlir").read_text(),
                     (folder / "qkt_after.mlir").read_text(), 0)
    q = (np.arange(24, dtype=np.float32) % 7 - 3).reshape(1, 2, 3, 4)
    k = (np.arange(32, dtype=np.float32) % 5 - 2).reshape(1, 2, 4, 4)
    before, after, wrong = [
        lower_dot(fn, q.shape, k.shape) for fn in (qkt_before, qkt_after, qkt_wrong)
    ]
    validate(before, after, 0)
    expected = q @ k.swapaxes(-1, -2)
    for module, fn in [(before, qkt_before), (after, qkt_after)]:
        np.testing.assert_array_equal(interpret(module, q, k), expected)
        np.testing.assert_array_equal(jax.jit(fn)(q, k), expected)

    # Turn this RHS access witness into a numerical counterexample. A unit
    # query selects the differing depth, and a unit key selects its source.
    bad = validate(before, wrong, 1)["witness"]
    if bad["side"] != "rhs":
        raise ValueError("this sample expects a right operand mismatch")
    batch, head, key, depth = bad["canonical"]
    q.fill(0)
    k.fill(0)
    q[batch, head, 0, depth] = 1
    k[tuple(bad["before_input"])] = 1
    index = (batch, head, 0, key)
    observed = {}
    for name, module, fn in [("before", before, qkt_before), ("correct", after, qkt_after),
                             ("incorrect", wrong, qkt_wrong)]:
        output = interpret(module, q, k)
        np.testing.assert_array_equal(jax.jit(fn)(q, k), output)
        observed[name] = float(output[index])
    if observed != {"before": 1.0, "correct": 1.0, "incorrect": 0.0}:
        raise ValueError(f"failed to replay witness: {observed}")
    # Exercise *every* key/depth basis position. Swapping these two axes
    # is invisible on the diagonal. Check the entire output in each runtime.
    pulses = []
    for row in range(k.shape[2]):
        for col in range(k.shape[3]):
            q.fill(0)
            k.fill(0)
            q[batch, head, 0, col] = 1
            k[batch, head, row, col] = 1
            record = [row, col]
            for module, fn, keys in ((before, qkt_before, k.swapaxes(-1, -2)),
                                     (after, qkt_after, k.swapaxes(-1, -2)),
                                     (wrong, qkt_wrong, k)):
                answer = interpret(module, q, k)
                np.testing.assert_array_equal(answer, q @ keys)
                np.testing.assert_array_equal(jax.jit(fn)(q, k), answer)
                record.append(float(answer[batch, head, 0, row]))
            if record[2:] != [1.0, 1.0, float(row == col)]:
                raise ValueError(f"unexpected basis result {record}")
            pulses.append(record)
    print(json.dumps({
        "abstract_pair": large,
        "small_example": {
            "query_shape": q.shape, "key_shape": k.shape,
            "reference_matches_numpy_and_jax_cpu": True,
            "pulse_output_index": index, "values": observed,
            "operand_witness": bad,
            "basis_columns": ["key", "depth", "before", "correct", "incorrect"],
            "basis_rows": pulses,
        },
    }, indent=2))


if __name__ == "__main__":
    with jax.default_device(jax.devices("cpu")[0]):
        main()
