"""Exercise dot_general dimension order with generated JAX StableHLO.

The corpus uses two batch, two free and two contracting axes per operand.
Small integers make every tested sum exact. A simultaneous reordering of
both contracting lists is intentionally rejected by the stronger access
check even when the final integer results agree.
"""

import json
from pathlib import Path
import random
import sys

from jax import lax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from export_examples import lower_dot
from replay_qkt import interpret, validate


def permute(rng):
    perm = rng.sample(range(6), 6)
    i, j = perm.index(2), perm.index(3)
    if i > j:  # The order of free axes must be unchanged.
        perm[i], perm[j] = perm[j], perm[i]
    return tuple(perm)


def original(a, b):
    def positions(perm, axes):
        return tuple(perm.index(i) for i in axes)

    def operation(x, y):
        contract = (positions(a, (4, 5)), positions(b, (4, 5)))
        batch = (positions(a, (0, 1)), positions(b, (0, 1)))
        return lax.dot_general(lax.transpose(x, a), lax.transpose(y, b), (contract, batch))

    return operation


def candidate(ca, cb):
    def operation(x, y):
        return lax.dot_general(x, y, ((ca, cb), ((0, 1), (0, 1))))
    return operation


def main():
    seed, rounds = 573, 8
    rng = random.Random(seed)
    for _ in range(rounds):
        a, b = permute(rng), permute(rng)
        lshape = (1, 2, 2, 3, 2, 2)
        rshape = (1, 2, 3, 2, 2, 2)
        x = (np.arange(48, dtype=np.int32) % 5 - 2).reshape(lshape)
        y = (np.arange(48, dtype=np.int32) % 7 - 3).reshape(rshape)

        def lower(fn):
            return lower_dot(fn, lshape, rshape, np.int32)

        before = lower(original(a, b))
        ascending, descending = (4, 5), (5, 4)
        correct = lower(candidate(ascending, ascending))
        wrong = lower(candidate(ascending, descending))
        reordered = lower(candidate(descending, descending))
        validate(before, correct, 0)
        mismatch = validate(before, wrong, 1)["witness"]
        if mismatch["side"] != "rhs":
            raise ValueError(f"expected a right operand mismatch: {mismatch}")
        validate(before, reordered, 1)

        expected = np.einsum("bhijuv,bhkluv->bhijkl", x, y)
        for program in [before, correct, reordered]:
            np.testing.assert_array_equal(interpret(program, x, y), expected)
        other = np.einsum("bhijuv,bhklvu->bhijkl", x, y)
        np.testing.assert_array_equal(interpret(wrong, x, y), other)
        if np.array_equal(expected, other):
            raise ValueError("the negative example stopped distinguishing the programs")
    print(json.dumps({"seed": seed, "multi_axis_dot_pairs": 3 * rounds,
                      "preserved_order": rounds, "changed_result": rounds,
                      "changed_order_only": rounds}))


if __name__ == "__main__":
    main()
