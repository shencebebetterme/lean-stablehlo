"""Compare the Lean validator with StableHLO's reference interpreter.

Each pair is evaluated on distinct input labels. Since these operators only
copy values, the labels identify every source coordinate. On rejection we
also execute the reported one-hot input to verify the counterexample.
"""

import argparse
from collections import Counter
import json
from math import prod
from pathlib import Path
import random
import subprocess
import sys

from jax.interpreters.mlir import make_ir_context
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import stablehlo
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import check_mlir
from test_cli import broadcast, chain, reshape, transpose


def ir_type(shape):
    return "tensor<" + "".join(f"{d}x" for d in shape) + "i32>"


def module(shape, steps):
    """Render checked attribute candidates in StableHLO assembly."""
    src, val = ir_type(shape), "%arg0"
    body = []
    for k, step in enumerate(steps):
        dst = ir_type(step["shape"])
        attr = ""
        if "permutation" in step:
            attr = f", dims = {step['permutation']}"
        if "broadcast_dimensions" in step:
            attr = f", dims = {step['broadcast_dimensions']}"
        body.append(f"%v{k} = stablehlo.{step['op']} {val}{attr} : ({src}) -> {dst}")
        src, val = dst, f"%v{k}"
    body.append(f"return {val} : {src}")
    signature = f"module {{ func.func @main(%arg0: {ir_type(shape)}) -> {src} {{"
    return "\n".join([signature, *body, "} }"])


def run_reference(text, values):
    with make_ir_context(), ir.Location.unknown():
        m = ir.Module.parse(text)
        if not m.operation.verify():
            raise ValueError("MLIR verifier rejected generated case")
        results = stablehlo.eval_module(m, [ir.DenseElementsAttr.get(values)])
        return np.array(results[0])


def permute(seq, perm):
    return [seq[d] for d in perm]


def cases(rng):
    """Eight families per round, including zero extents and scalar shapes."""
    def permutation(n):
        return rng.sample(range(n), n)

    rank = rng.randrange(5)
    shape = [rng.choice([0, 1, 1, 2, 3]) for _ in range(rank)]
    size = prod(shape)
    p, q = permutation(rank), permutation(rank)
    mid = permute(shape, p)
    end = permute(mid, q)
    first, second = transpose(mid, p), transpose(end, q)
    yield chain(shape, [reshape(size), reshape(*end)], [reshape(*end)])
    yield chain(shape, [first, second], [transpose(end, permute(p, q))])
    inv = [p.index(i) for i in range(rank)]
    yield chain(shape, [first, transpose(shape, inv)], [])
    yield chain(shape, [first, reshape(size)], [reshape(size)])

    out_rank = rank + rng.randint(1, 2)
    dims = permutation(out_rank)[:rank]
    out = [rng.randint(1, 3) for _ in range(out_rank)]
    for i, axis in enumerate(dims):
        if shape[i] != 1:
            out[axis] = shape[i]
    bc = broadcast(out, dims)
    perm = permutation(out_rank)
    target = permute(out, perm)
    fused = broadcast(target, [perm.index(axis) for axis in dims])
    yield chain(shape, [bc, transpose(target, perm)], [fused])
    yield chain(shape, [bc, transpose(target, perm), reshape(prod(out))],
                [bc, reshape(prod(out))])

    side = rng.randint(2, 4)
    cube = [side, side, side]
    yield chain(cube, [transpose(cube, permutation(3)), transpose(cube, permutation(3))], [])
    yield chain([side, side], [broadcast(cube, [0, 2])], [broadcast(cube, [2, 0])])


def verify(req):
    values = np.arange(prod(req["input"]), dtype=np.int32).reshape(req["input"])
    lhs, rhs = [module(req["input"], req[k]) for k in ("before", "after")]
    recovered = check_mlir.request(lhs, rhs)
    if req != recovered:
        raise ValueError(f"MLIR extraction changed the request: {recovered}")
    left, right = run_reference(lhs, values), run_reference(rhs, values)
    equal = np.array_equal(left, right)
    result = subprocess.run(
        [check_mlir.CHECKER, "-"], input=json.dumps(recovered), text=True,
        capture_output=True, timeout=20,
    )
    report = json.loads(result.stdout)
    if (result.returncode, report["status"]) != ((0, "equivalent") if equal else (1, "different")):
        raise ValueError(f"{report} disagrees with interpreter equivalence {equal}")
    if list(left.shape) != report["output_shape"] or left.shape != right.shape:
        raise ValueError(f"unexpected output shape: {left.shape}, {right.shape}, {report}")
    if not equal:
        witness = report["witness"]
        output = tuple(witness["output"]["index"])
        if np.ravel_multi_index(output, left.shape) != witness["output"]["offset"]:
            raise ValueError(f"invalid output coordinate in {report}")
        for source, data in [("before_input", left), ("after_input", right)]:
            pos = witness[source]
            if data[output] != pos["offset"] or values[tuple(pos["index"])] != pos["offset"]:
                raise ValueError(f"invalid input coordinate in {report}")
        pulse = np.zeros_like(values)
        pulse[tuple(witness["before_input"]["index"])] = 1
        if run_reference(lhs, pulse)[output] != 1 or run_reference(rhs, pulse)[output] != 0:
            raise ValueError(f"pulse does not distinguish this pair: {report}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--rounds", type=int, default=24)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    rng = random.Random(args.seed)
    status, methods = Counter(), Counter()
    positions = 0
    for k in range(args.rounds):
        for req in cases(rng):
            try:
                report = verify(req)
            except Exception:
                print(f"round {k}, seed {args.seed} failed", file=sys.stderr)
                print(json.dumps(req, indent=2), file=sys.stderr)
                raise
            status[report["status"]] += 1
            methods[report["method"]] += 1
            positions += report["output_elements"]
    print(json.dumps({
        "stablehlo": stablehlo.get_current_version(), "seed": args.seed,
        "pairs": sum(status.values()), "status": status, "methods": methods,
        "positions": positions, "replayed_pulses": status["different"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
