#!/usr/bin/env python3
"""Lower JAX projections, check their MLIR and execute the resulting graphs.

Only compile examples built here from trusted inputs. The negative example
is deliberately constructed for differential testing.
"""

import argparse
import json

import jax
import jax.numpy as jnp
import numpy as np

from check_mlir import ROOT, ir, make_ir_context, require, stablehlo
from fuse_qkv import checked_candidate
import qkv_mlir


def project(x, w):
    return jax.lax.dot_general(
        x, w, (((x.ndim - 1,), (1,)), ((), ())), preferred_element_type=jnp.int32,
    )


@jax.jit
def qkv(x, q, k, v):
    return project(x, q), project(x, k), project(x, v)


def affine_qkv(u, zero, q, k, v):
    """MatMulInteger with a shared u8 activation and symmetric i8 weights."""
    x = (u.astype(jnp.int16) - 128).astype(jnp.int8)
    raw = qkv(x, q, k, v)
    factor = 128 - zero.astype(jnp.int32)
    return tuple(acc + factor * jnp.sum(w, axis=1, dtype=jnp.int32)
                 for acc, w in zip(raw, (q, k, v), strict=True))


def lower(fn, *args):
    return str(fn.lower(*args).compiler_ir(dialect="stablehlo"))


def standalone(frame=(16, 64), depth=384, widths=(384, 384, 384)):
    return lower(qkv, jax.ShapeDtypeStruct((*frame, depth), np.int8),
                 *(jax.ShapeDtypeStruct((w, depth), np.int8) for w in widths))


def swap_qk(fused, function="main"):
    """Inject a type-correct fault into the port mapping of a trusted example."""
    with make_ir_context():
        module, site, _, _, outputs = qkv_mlir.select(fused, function)
        require(site.widths[0] == site.widths[1], "Q and K must have equal widths to exchange them")
        fn = next(f for f in module.body.operations if f.name.value == function)
        ret = list(fn.body.blocks[0].operations)[-1]
        ret.operands[0], ret.operands[1] = outputs[1], outputs[0]
        require(module.operation.verify(), "the control must be a well-typed module")
        return str(module)


def checked_graphs(before, function="main"):
    code, good, fused, proof = checked_candidate(before, function=function)
    require(code == 0, f"expected a positive theorem: {good}")
    wrong = swap_qk(fused, function)
    code, bad, released, negative = checked_candidate(before, wrong, function)
    require(code == 1 and released is None and bad["witness"]["port"] == "query",
            f"expected a query witness: {bad}")
    return ({"original": before, "fused": fused, "swapped": wrong},
            {"fused": good, "swapped": bad}, {"fused": proof, "swapped": negative})


def interpret(text, *arrays):
    with make_ir_context(), ir.Location.unknown():
        mod = ir.Module.parse(text)
        require(mod.operation.verify(), "interpreter received invalid MLIR")
        inputs = [ir.DenseElementsAttr.get(
            np.ascontiguousarray(x) if x.ndim else x, signless=x.dtype.kind != "u",
        ) for x in arrays]
        return tuple(np.array(item) for item in stablehlo.eval_module(mod, inputs))


class CPU:
    """Compile the exact text through XLA, including any MLIR changes."""

    def __init__(self, text):
        self.device = jax.devices("cpu")[0]
        self.executable = self.device.client.compile_and_load(text, [self.device])

    def __call__(self, *args):
        buffers = [jax.device_put(x, self.device) for x in jax.tree.leaves(args)]
        return tuple(np.asarray(x) for x in self.executable.execute(buffers))

    def hlo(self):
        return self.executable.hlo_modules()[0].to_string()


def compare(actual, expected):
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b, strict=True)


def check_examples(write):
    graphs, reports, _ = checked_graphs(standalone())
    for name, text in graphs.items():
        path = ROOT / f"examples/mlir/qkv_{name}.mlir"
        if write:
            path.write_text(text)
        else:
            require(path.read_text() == text, f"stale checked-in example {path}")
    return reports["fused"]


def witness():
    graphs, reports, _ = checked_graphs(standalone((2, 3), 4, (5, 5, 2)))
    bad = reports["swapped"]["witness"]
    args = [np.zeros(shape, np.int8) for shape in ((2, 3, 4), (5, 4), (5, 4), (2, 4))]
    args[0][tuple(bad["activation_one"])] = 1
    args[1][tuple(bad["weight_one"])] = 1
    values = {}
    for name, text in graphs.items():
        result = interpret(text, *args)
        compare(CPU(text)(*args), result)
        values[name] = int(result[0][tuple(bad["output_index"])])
    require(values == {"original": 1, "fused": 1, "swapped": 0}, f"unexpected witness: {values}")
    return values


def affine():
    rng = np.random.default_rng(384)
    u = rng.integers(0, 256, (2, 3, 384), np.uint8)
    weights = [rng.integers(-128, 128, (n, 384), np.int8) for n in (8, 2, 2)]
    before = lower(jax.jit(affine_qkv), u, np.array(0, np.uint8), *weights)
    code, report, fused, _ = checked_candidate(before, function="qkv")
    require(code == 0 and report["theorem"] == "CorrectAffine", "missing affine certificate")
    count = 0
    for text in (before, fused):
        compiled = CPU(text)
        for zero in (0, 117, 255):
            args = (u, np.array(zero, np.uint8), *weights)
            expected = tuple(((u.astype(np.int64) - zero) @ w.T).astype(np.int32) for w in weights)
            compare(compiled(*args), expected)
            compare(interpret(text, *args), expected)
            count += sum(a.size for a in expected)
    return count


def boundary():
    depth = 131071
    x = np.full((1, depth), -128, np.int8)
    x[0, -1] = 1
    before = standalone((1,), depth, (1, 1, 1))
    code, report, fused, _ = checked_candidate(before)
    require(code == 0 and report["theorem"] == "Correct", "unexpected signed boundary result")
    expected = (depth - 1) * 16384 + 1  # A float32 accumulator would lose the final one.
    for text in (before, fused):
        compare(CPU(text)(x, x, x, x), [np.array([[expected]], np.int32)] * 3)
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-examples", action="store_true")
    args = parser.parse_args()
    print(json.dumps({"minilm_shape": check_examples(args.write_examples),
                      "query_at_origin": witness(), "affine_comparisons_per_engine": affine(),
                      "signed_boundary": boundary()}, indent=2))


if __name__ == "__main__":
    main()
