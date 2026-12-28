#!/usr/bin/env python3
"""Fold transpose chains into 2-D convolution dimension numbers after Lean replay."""
import argparse
from dataclasses import dataclass
import json
from math import prod
from pathlib import Path
import subprocess
import sys

import numpy as np

from check_mlir import (
    ir, layout, make_ir_context, require, stablehlo, tensor, validate_attributes,
)
from proof_gate import require_kernel

CONV = "stablehlo.convolution"
TRANSPOSE = "stablehlo.transpose"
ALLOWED = {
    "batch_group_count", "feature_group_count", "dimension_numbers", "precision_config",
    "window_strides", "padding", "lhs_dilation", "rhs_dilation", "window_reversal",
}


def chain(ops):
    # Direction: final physical axis -> axis before the explicit transposes.
    order = list(range(4))
    for op in ops:
        order = [order[i] for i in op["permutation"]]
    return order


@dataclass
class Plan:
    signature: tuple
    geometry: tuple
    paths: list
    dims: list
    result: list

    def folded(self):
        x, w, y = (chain(path) for path in self.paths)
        a, b, c = self.dims
        return [[x[i] for i in a], [w[i] for i in b], [y.index(i) for i in c]]

    def lean(self):
        def ops(seq):
            return "[" + ", ".join(f'.transpose {s["shape"]} {s["permutation"]}' for s in seq) + "]"

        n, c, f, h, w = self.geometry
        window = lambda params: "⟨" + ", ".join(map(str, params)) + "⟩"
        return (f"⟨⟨{n}, {c}, {f}, {window(h)}, {window(w)}⟩,\n"
                f"   {ops(self.paths[0])}, {ops(self.paths[1])},\n"
                f"   {self.dims[0]}, {self.dims[1]}, {self.dims[2]},\n"
                f"   {self.result}, {ops(self.paths[2])}⟩")

    def terms(self):
        _, c, _, h, w = self.geometry
        return prod(self.signature[2]) * c * h[1] * w[1]


def shape(value, dtype):
    sizes, element = tensor(value.type)
    require(element == dtype, "expected a common element type")
    require(len(sizes) == 4 and min(sizes) > 0, "expected four positive static dimensions")
    return sizes


def dimensions(conv):
    d = stablehlo.ConvDimensionNumbers(conv.attributes["dimension_numbers"])
    result = [
        [d.input_batch_dimension, *d.input_spatial_dimensions, d.input_feature_dimension],
        [*d.kernel_spatial_dimensions, d.kernel_input_feature_dimension, d.kernel_output_feature_dimension],
        [d.output_batch_dimension, *d.output_spatial_dimensions, d.output_feature_dimension],
    ]
    require(all(sorted(perm) == [0, 1, 2, 3] for perm in result), "expected rank-four dimension numbers")
    return result


def geometry(conv, dtype, axes):
    attrs = conv.attributes
    require(set(attrs) <= ALLOWED, "unexpected convolution attributes")
    for name in ("feature_group_count", "batch_group_count"):
        require(attrs[name].value == 1, f"{name} must be 1")
    if "precision_config" in attrs:
        config = [str(entry) for entry in attrs["precision_config"]]
        require(config == ["#stablehlo<precision DEFAULT>"] * 2, "expected two DEFAULT precisions")

    def vector(name, default):
        result = list(attrs[name]) if name in attrs else [default, default]
        require(len(result) == 2, f"expected two {name} entries")
        return result

    require(vector("lhs_dilation", 1) == [1, 1], "input dilation unsupported")
    require(vector("window_reversal", False) == [False, False], "reversed windows unsupported")
    strides = vector("window_strides", 1)
    dilations = vector("rhs_dilation", 1)
    require(min(*strides, *dilations) > 0, "expected positive strides and kernel dilations")
    pad = np.asarray(attrs["padding"]).tolist() if "padding" in attrs else [[0, 0], [0, 0]]
    require(len(pad) == 2 and all(len(row) == 2 and min(row) >= 0 for row in pad),
            "expected nonnegative padding on two spatial dimensions")
    image, kernel = [shape(value, dtype) for value in conv.operands]
    n, h, w, c = (image[i] for i in axes[0])
    kh, kw, channels, features = (kernel[i] for i in axes[1])
    require(c == channels, "input channel mismatch")
    return (n, c, features, [h, kh, strides[0], dilations[0], *pad[0]],
            [w, kw, strides[1], dilations[1], *pad[1]])


def extract(text):
    """Re-read the complete module. No proposed axis maps are trusted."""
    with make_ir_context():
        mod = ir.Module.parse(text)
        require(mod.operation.verify(), "MLIR verification failed")
        functions = list(mod.body.operations)
        require(len(functions) == 1 and functions[0].operation.name == "func.func",
                "expected one function")
        fn = functions[0]
        validate_attributes(mod, fn)
        require(fn.name.value == "main" and len(fn.body.blocks) == 1, "expected single block @main")
        block = fn.body.blocks[0]
        values = list(block.arguments)
        require(len(values) == 2 and len(fn.type.results) == 1, "expected two inputs and one result")
        dtype = tensor(values[0].type)[1]
        require(dtype in {"f16", "bf16", "f32", "i32"}, "unsupported convolution element type")
        left, right = (shape(arg, dtype) for arg in values)
        ops = list(block.operations)
        require(ops and ops[-1].operation.name == "func.return", "expected func.return")
        ret = ops.pop()
        require(len(ret.operands) == 1 and not len(ret.attributes), "invalid return")
        paths = [[], [], []]
        conv = None
        for step in ops:
            if step.operation.name == CONV:
                require(conv is None and list(step.operands) == values, "unexpected convolution operands")
                conv = step
                values = [step.results[0]]
                continue
            require(step.operation.name == TRANSPOSE, "only transpose chains are supported")
            slot, item = layout(step, values, dtype)
            paths[slot if conv is None else 2].append(item)
        require(conv is not None and ret.operands[0] == values[0], "expected one live convolution")
        axes = dimensions(conv)
        geom = geometry(conv, dtype, axes)
        return Plan((left, right, shape(values[0], dtype), dtype), geom, paths, axes,
                    shape(conv.results[0], dtype))


def propose(text):
    plan = extract(text)
    require(any(plan.paths), "no transposes to fold")
    x, w, y = plan.folded()
    with make_ir_context(), ir.Location.unknown():
        mod = ir.Module.parse(text)
        block = list(mod.body.operations)[0].body.blocks[0]
        ops = list(block.operations)
        conv = next(op for op in ops if op.operation.name == CONV)
        conv.attributes["dimension_numbers"] = stablehlo.ConvDimensionNumbers.get(
            x[0], x[3], x[1:3], w[2], w[3], w[:2], y[0], y[3], y[1:3])
        for i in range(2):
            conv.operands[i] = block.arguments[i]
        ret = ops[-1]
        conv.results[0].set_type(ret.operands[0].type)
        ret.operands[0] = conv.results[0]
        for op in reversed(ops[:-1]):
            if op.operation.name == TRANSPOSE:
                op.operation.erase()
        require(mod.operation.verify(), "folded module failed MLIR verification")
        return str(mod)


def certificate(a, b, positive):
    lhs, rhs, out, _ = a.signature
    result = f"""import StableHLO.ConvImport
open StableHLO

def rewrite : Conv.Request :=
  ⟨{lhs}, {rhs}, {out},
   {a.lean()},
   {b.lean()}⟩

"""
    if positive:
        return result + f"""theorem checked : rewrite.Preserves {a.terms()} :=
  rewrite.preserves_of_accepts {a.terms()} (by decide +kernel)
#print axioms checked
"""
    # A negative check only means that this rule did not establish the rewrite.
    return result + f"""theorem refused : rewrite.accepts {a.terms()} = false :=
  by decide +kernel
#print axioms refused
"""


def replay(source, theorem):
    try:
        require_kernel(source, theorem)
    except ValueError:
        return False
    return True


def checked_pair(before, after):
    """Certificate inputs are extracted afresh from the text that will actually be returned."""
    a, b = extract(before), extract(after)
    require(a.signature == b.signature, "function types differ")
    source = certificate(a, b, True)
    if replay(source, "checked"):
        report = {"status": "same_inputs", "kernel_replay": True, "ordered_pairs": a.terms(),
                  "output_shape": a.signature[2], "canonical_axes": b.folded(),
                  "removed_transposes": sum(map(len, a.paths))-sum(map(len, b.paths))}
        return 0, report, after, source
    require(replay(certificate(a, b, False), "refused"), "Lean replay failed")
    return 1, {"status": "not_certified", "kernel_replay": True,
               "same_geometry": a.geometry == b.geometry,
               "before_axes": a.folded(), "after_axes": b.folded()}, None, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="one module containing a single convolution")
    parser.add_argument("--candidate", type=Path, help="check this alternative instead of folding")
    parser.add_argument("--emit-lean", action="store_true", help="print the checked certificate")
    args = parser.parse_args()
    try:
        before = args.input.read_text(encoding="utf-8")
        after = args.candidate.read_text(encoding="utf-8") if args.candidate else propose(before)
        status, report, result, proof = checked_pair(before, after)
        print(json.dumps(report), file=sys.stderr)
        if not status:
            sys.stdout.write(proof if args.emit_lean else result)
        return status
    except (ValueError, OSError, ir.MLIRError, subprocess.SubprocessError) as exc:
        print(json.dumps({"status": "invalid", "error": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
