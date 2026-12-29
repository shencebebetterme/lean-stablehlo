"""A closed family of shape-polymorphic JAX exports and a strict MLIR reader."""

import re

import jax
from jax import export
from jax.interpreters.mlir import make_ir_context
from jaxlib.mlir import ir
import numpy as np


def make_export(max_batch=3, min_blocks=2, max_blocks=5, block=4, bias=4, rows=2):
    def blocked(x, y):
        t = x.reshape(x.shape[0], -1, block)
        return jax.lax.slice_in_dim(t + y, 0, rows, axis=1)

    scope = export.SymbolicScope(
        [f"b <= {max_batch}", f"k >= {min_blocks}", f"k <= {max_blocks}"]
    )
    shape = export.symbolic_shape(f"b, {block}*k", scope=scope)
    return export.export(jax.jit(blocked))(
        jax.ShapeDtypeStruct(shape, np.float32),
        jax.ShapeDtypeStruct((1, 1, bias), np.float32),
    )


def canonical(text):
    module = ir.Module.parse(text)
    if not module.operation.verify():
        raise ValueError("invalid StableHLO")
    return module.operation.get_asm(enable_debug_info=False)


def read_export(path):
    """Infer candidate parameters, then check *all* SSA, assertions and helpers.

    Error messages are hints only. A forged string cannot bypass comparison
    against a fresh JAX export. This intentionally rejects equivalent graphs.
    """
    with make_ir_context():
        text = canonical(path.read_text(encoding="utf-8"))
        module = ir.Module.parse(text)
        main = next(fn for fn in module.body.operations if fn.name.value == "main")
        _, y = main.type.inputs
        out, = main.type.results
        _, _, bias = ir.RankedTensorType(y).shape
        _, rows, block = ir.RankedTensorType(out).shape
        bounds = []
        for field in ("b <= ", "k >= ", "k <= "):
            match = re.search(r"symbolic shape constraint " + field + r"([0-9]+)\.", text)
            if not match:
                raise ValueError(f"missing guard for {field}")
            bounds.append(int(match[1]))
        params = (*bounds, block, bias, rows)
        if any(not 0 < n < 2**31 for n in params):
            raise ValueError("unsupported shape parameters")
        if text != canonical(make_export(*params).mlir_module()):
            raise ValueError("unsupported module or changed guard, operation or signature")
    return params


if __name__ == "__main__":
    with make_ir_context():
        print(canonical(make_export().mlir_module()).rstrip())
