"""A closed family of shape-polymorphic JAX exports and a strict MLIR reader."""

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


def verified(text):
    module = ir.Module.parse(text)
    if not module.operation.verify():
        raise ValueError("invalid StableHLO")
    return module


def canonical(text):
    return verified(text).operation.get_asm(enable_debug_info=False)


def generic(module):
    # Compare generic IR, including attributes elided by dialect-specific printers.
    return module.operation.get_asm(enable_debug_info=False, print_generic_op_form=True)


def require(test):
    if not test:
        raise ValueError("unsupported module or changed shape assertion")


def producer(value, name):
    owner = value.owner
    require(isinstance(owner, ir.Operation) and owner.name == name)
    return owner


def literal(value):
    op = producer(value, "stablehlo.constant")
    require(str(value.type) == "tensor<i32>")
    return ir.DenseIntElementsAttr(op.attributes["value"])[0]


def assertion_bounds(main, block):
    """Trace all predicates from @shape_assertion to matrix dimensions.
    Never infer an inequality from the human-readable error_message.
    """
    matrix = main.entry_block.arguments[0]
    calls = [op for op in main.entry_block.operations
             if op.operation.name == "stablehlo.custom_call"]
    require(len(calls) == (5 if block == 1 else 6))

    def predicate(call, direction, rhs):
        require(call.call_target_name.value == "shape_assertion" and call.has_side_effect.value)
        op = producer(call.operands[0], "stablehlo.compare")
        require(str(op.attributes["comparison_direction"]) ==
                f"#stablehlo<comparison_direction {direction}>")
        require(str(op.attributes["compare_type"]) == "#stablehlo<comparison_type SIGNED>")
        require(literal(op.operands[1]) == rhs)
        return op.operands[0]

    def dimension(value, axis):
        op = producer(value, "stablehlo.get_dimension_size")
        require(op.operands[0] == matrix and op.attributes["dimension"].value == axis)

    def divmod_result(value, index):
        op = producer(value, "func.call")
        require(op.attributes["callee"].value == "divmod" and value == op.results[index])
        require(literal(op.operands[1]) == block)
        dimension(op.operands[0], 1)

    def blocks(value):
        if block == 1:
            dimension(value, 1)
        else:
            divmod_result(value, 0)

    def bound(call, *, upper, batch=False):
        op = producer(predicate(call, "GE", 0), "stablehlo.add")
        value, offset = op.operands
        if upper:
            value, factor = producer(value, "stablehlo.multiply").operands
            require(literal(factor) == -1)
        if batch or block == 1:
            value = producer(value, "stablehlo.convert").operands[0]
        if batch:
            dimension(value, 0)
        else:
            blocks(value)
        return literal(offset) if upper else -literal(offset)

    dimension(predicate(calls[0], "GE", 1), 0)
    if block != 1:
        divmod_result(predicate(calls[1], "EQ", 0), 1)
    blocks(predicate(calls[-4], "GE", 1))
    return (bound(calls[-3], upper=True, batch=True),
            bound(calls[-2], upper=False), bound(calls[-1], upper=True))


def read_export(mlir):
    """Infer candidate parameters from SSA, then compare the entire JAX module."""
    with make_ir_context():
        module = verified(mlir.decode("utf-8"))
        entries = [fn for fn in module.body.operations
                   if fn.operation.name == "func.func" and fn.name.value == "main"]
        require(len(entries) == 1)
        main = entries[0]
        _, y = main.type.inputs
        out, = main.type.results
        _, _, bias = ir.RankedTensorType(y).shape
        _, rows, block = ir.RankedTensorType(out).shape
        params = (*assertion_bounds(main, block), block, bias, rows)
        if any(not 0 < n < 2**31 for n in params):
            raise ValueError("unsupported shape parameters")
        if generic(module) != generic(verified(make_export(*params).mlir_module())):
            raise ValueError("unsupported module or changed guard, operation or signature")
    return params


if __name__ == "__main__":
    with make_ir_context():
        print(canonical(make_export().mlir_module()).rstrip())
