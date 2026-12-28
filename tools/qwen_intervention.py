"""Find adjacent hybrid executions whose greedy next tokens differ.

Only used if the pure XLA plans already give distinct predictions. Neither the
hybrid plans nor this empirical diagnostic are candidates released by the gate.
"""

import numpy as np

from check_mlir import require
from minilm_graph import exact
from qwen_kernels import bits, delta, digest, logit_summary


def adjacent(size, at, first, last):
    """Bisection with different endpoint labels. No monotonicity assumption."""
    require(size > 0 and first != last, "need distinct endpoints")
    lo, hi = 0, size
    while hi > lo + 1:
        mid = (hi + lo) // 2
        if at(mid) == first:
            lo = mid
        else:
            hi = mid
    return lo


def isolate(partition, kernels, feed, original, grouped, save=None):
    """First exchange whole sites, then exchange flattened outputs at one site."""
    first, last = original["token"], grouped["token"]
    if first == last:
        return None
    calls = partition.calls
    runs = 0

    def evaluate(sites, elements=None):
        nonlocal runs
        runs += 1
        i = 0
        tap = {}

        def execute(call, x, y):
            nonlocal i
            j, i = i, i + 1
            if elements is not None and j == sites:
                left = kernels.product(call, x, y, "original")
                right = kernels.product(call, x, y, "grouped")
                require(0 <= elements <= left.size, "invalid element cut")
                mixed = left.copy()
                mixed.flat[:elements] = right.ravel()[:elements]
                tap.update(lhs=x, rhs=y, result=mixed)
                return (mixed,)
            return (kernels.product(call, x, y, "grouped" if j < sites else "original"),)

        state = partition.execute(feed, execute)
        require(i == len(calls), "incomplete product trace")
        return logit_summary(state["logits"]), tap

    site = adjacent(len(calls), lambda n: evaluate(n)[0]["token"], first, last)
    before, tap = evaluate(site, 0)
    size = tap["result"].size
    after, _ = evaluate(site, size)
    require(before["token"] == first and after["token"] != first, "site intervention did not replay")
    offset = adjacent(size, lambda n: evaluate(site, n)[0]["token"], before["token"], after["token"])
    low, a = evaluate(site, offset)
    high, b = evaluate(site, offset + 1)
    require(low["token"] != high["token"], "scalar intervention did not replay")
    for key in ("lhs", "rhs"):
        exact("isolated " + key, a[key], b[key])
    require(delta(a["result"], b["result"])["bits_changed"] == 1, "expected one changed output scalar")
    coord = tuple(map(int, np.unravel_index(offset, a["result"].shape)))
    batch, head, row, col = coord
    kv_head = head // kernels.geometry.groups
    lhs, rhs = a["lhs"][batch, head, row], a["rhs"][batch, kv_head, :, col]
    if save:
        # The full operands preserve the compiler's matrix shape and schedule.
        # No parameters, token embeddings or raw prompts are written here.
        np.savez(save, lhs=a["lhs"], rhs=a["rhs"], index=np.array(coord, np.int64),
                 original=a["result"][coord], grouped=b["result"][coord])
    for summary, execution in ((low, a), (high, b)):
        value = execution["result"][coord]
        summary.update(scalar=float(value), scalar_bits=f"{bits(value):08x}")
    return {"kind": calls[site].kind, "layer": calls[site].layer, "earlier_grouped_sites": site,
            "earlier_grouped_elements": offset, "output": coord, "kv_head": kv_head, "shape": a["result"].shape,
            "left_sha256": digest(lhs), "right_sha256": digest(rhs), "changed_scalars": 1,
            "hybrid_runs": runs, "old_scalar": low, "new_scalar": high}
