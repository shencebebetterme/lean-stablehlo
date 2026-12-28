#!/usr/bin/env python3
"""Translate two restricted, verified StableHLO MLIR functions for shlo-check.

The parser and attribute extraction are part of the trusted import boundary.
Use --dump-json to inspect the exact input to the Lean validator.
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys

try:
    from jax.interpreters.mlir import make_ir_context
    from jaxlib.mlir import ir
except ImportError:
    sys.exit("Install the MLIR reader with python -m pip install -r requirements-mlir.txt")

ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / ".lake/build/bin/shlo-check"
ELEMENTS = {
    "i1", "i2", "i4", "i8", "i16", "i32", "i64", "ui2", "ui4", "ui8", "ui16",
    "ui32", "ui64", "f16", "bf16", "f32", "f64", "complex<f32>", "complex<f64>",
}
OPS = {
    "stablehlo.reshape": None,
    "stablehlo.transpose": "permutation",
    "stablehlo.broadcast_in_dim": "broadcast_dimensions",
}


@dataclass
class Function:
    shape: list[int]
    dtype: str
    steps: list[dict]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def tensor(typ):
    require(ir.RankedTensorType.isinstance(typ), f"expected ranked tensor, got {typ}")
    value = ir.RankedTensorType(typ)
    require(value.has_static_shape, f"dynamic shape unsupported: {typ}")
    require(value.encoding is None, f"encoded tensor unsupported: {typ}")
    dtype = str(value.element_type)
    require(dtype in ELEMENTS, f"unsupported element type {dtype}")
    return list(value.shape), dtype


def validate_attributes(module, fn):
    """Allow ordinary single-device JAX metadata, no sharding or ABI attributes."""
    attrs = module.operation.attributes
    extra = set(attrs) - {"sym_name", "mhlo.num_replicas", "mhlo.num_partitions"}
    require(not extra, f"unsupported module attributes: {sorted(extra)}")
    for key in ("mhlo.num_replicas", "mhlo.num_partitions"):
        if key in attrs:
            require(ir.IntegerAttr.isinstance(attrs[key]) and attrs[key].value == 1,
                    f"{key} must be 1")
    attrs = fn.attributes
    extra = set(attrs) - {"function_type", "sym_name", "sym_visibility", "arg_attrs", "res_attrs"}
    require(not extra, f"unsupported function attributes: {sorted(extra)}")
    if "sym_visibility" in attrs:
        require(str(attrs["sym_visibility"]) == '"public"', "function must be public")
    for key in ("arg_attrs", "res_attrs"):
        if key in attrs:
            for entry in attrs[key]:
                for attr in entry:
                    require(attr.name == "jax.result_info" and key == "res_attrs",
                            f"unsupported function metadata: {attr.name}")


def extract(text: str) -> Function:
    """Require the entire body to be a single use chain ending in return."""
    with make_ir_context():
        module = ir.Module.parse(text)
        require(module.operation.verify(), "MLIR verifier rejected the module")
        body = list(module.body.operations)
        require(len(body) == 1 and body[0].operation.name == "func.func",
                "expected exactly one func.func")
        fn = body[0]
        validate_attributes(module, fn)
        require(fn.name.value == "main", "expected @main")
        require(len(fn.body.blocks) == 1, "expected one basic block")
        block = fn.body.blocks[0]
        require(len(block.arguments) == 1 and len(fn.type.results) == 1,
                "expected one input and one result")
        current = block.arguments[0]
        shape, dtype = tensor(current.type)
        ops = list(block.operations)
        require(ops and ops[-1].operation.name == "func.return", "expected func.return")
        steps = []
        for step in ops[:-1]:
            name = step.operation.name
            require(name in OPS, f"unsupported operation {name}")
            require(len(step.operands) == len(step.results) == 1, f"invalid arity at {name}")
            require(step.operands[0] == current, f"nonlinear SSA use at {name}")
            current = step.results[0]
            dims, result_type = tensor(current.type)
            require(dtype == result_type, f"element type change at {name}")
            key = OPS[name]
            expected = {key} if key else set()
            require(set(step.attributes) == expected, f"unexpected attributes on {name}")
            item = {"op": name.removeprefix("stablehlo."), "shape": dims}
            if key:
                item[key] = list(step.attributes[key])
            steps.append(item)
        ret = ops[-1]
        require(len(ret.operands) == 1 and ret.operands[0] == current, "unused final SSA value")
        require(not len(ret.attributes), "unexpected return attributes")
        return Function(shape, dtype, steps)


def request(before: str, after: str) -> dict:
    lhs, rhs = extract(before), extract(after)
    require(lhs.shape == rhs.shape and lhs.dtype == rhs.dtype, "input signatures differ")
    return {"input": lhs.shape, "before": lhs.steps, "after": rhs.steps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--limit", type=int, help="maximum row-major scan length")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dump-json", action="store_true", help="only print the extracted request")
    mode.add_argument("--emit-lean", action="store_true", help="emit a certificate on decisive results")
    args = parser.parse_args()
    try:
        req = request(args.before.read_text(), args.after.read_text())
        if args.dump_json:
            print(json.dumps(req, indent=2))
            return 0
        cmd = [CHECKER]
        if args.emit_lean:
            cmd.append("--emit-lean")
        if args.limit is not None:
            cmd.extend(["--limit", str(args.limit)])
        require(CHECKER.is_file(), "run 'lake build' first")
        return subprocess.run(cmd + ["-"], text=True, input=json.dumps(req)).returncode
    except (ValueError, OSError, ir.MLIRError) as error:
        print(json.dumps({"status": "invalid", "error": str(error)}))
        return 2


if __name__ == "__main__":
    sys.exit(main())
