"""Extract the exact signed-byte projection grammar from verified StableHLO."""

from dataclasses import dataclass

from check_mlir import ir, make_ir_context, require, stablehlo, tensor, validate_attributes


PORTS = ("query", "key", "value")


@dataclass(frozen=True)
class Site:
    frame: tuple[int, ...]
    depth: int
    widths: tuple[int, ...]
    calls: int
    context: tuple

    @property
    def starts(self):
        q, k, _ = self.widths
        return (0, q, q + k)

    def result(self, width):
        return [*self.frame, width], "i32"


def attributes(op):
    return tuple((k, str(op.attributes[k])) for k in sorted(op.attributes))


def select(text, function):
    """Validate a standalone @main or one private callee of @main.

    The surrounding graph is outside the fragment. Retain it, in generic
    MLIR form, for an exact comparison on both sides of the gate.
    """
    # Resource blobs can live outside a function's printed body. This gate
    # compares bodies independently, so reject modules with external resources.
    require("dense_resource<" not in text and "{-#" not in text,
            "resource-backed constants and metadata are unsupported")
    module = ir.Module.parse(text)
    require(module.operation.verify(), "MLIR verifier rejected the module")
    body = list(module.body.operations)
    require(all(f.operation.name == "func.func" for f in body), "expected only functions")
    functions = {f.name.value: f for f in body}
    require("main" in functions and function in functions, "missing entry point or callee")
    main, fn = functions["main"], functions[function]
    validate_attributes(module, main)
    require(len(main.body.blocks) == len(fn.body.blocks) == 1, "expected single-block functions")
    calls = 1
    if function == "main":
        require(len(body) == 1, "select the private callee in a multi-function module")
    else:
        require(set(fn.attributes) == {"sym_name", "function_type", "sym_visibility"} and
                str(fn.attributes["sym_visibility"]) == '"private"',
                "expected a private callee without ABI attributes")
        calls = sum(op.operation.name == "func.call" and op.attributes["callee"].value == function
                    for op in main.body.blocks[0].operations)
        require(calls > 0, "the selected function must be called directly by @main")

    context = (attributes(module.operation), tuple(
        ("selected", attributes(f)) if f.name.value == function else
        ("context", f.operation.get_asm(print_generic_op_form=True, use_local_scope=True)) for f in body))
    block = fn.body.blocks[0]
    args, ops = list(block.arguments), list(block.operations)
    require(len(args) == 4 and len(fn.type.results) == 3, "expected X, Q, K, V and three outputs")
    dims, element = tensor(args[0].type)
    require(element == "i8" and dims and min(dims) > 0, "expected X[frame...,D] with positive i8 shape")
    depth = dims[-1]
    require(depth <= 131071, "D exceeds the signed i32 accumulation bound")
    widths = []
    for port, w in zip(PORTS, args[1:], strict=True):
        shape, element = tensor(w.type)
        require(element == "i8" and len(shape) == 2 and shape[1] == depth and shape[0] > 0,
                f"expected {port}[channels,D] of signed bytes")
        widths.append(shape[0])
    site = Site(tuple(dims[:-1]), depth, tuple(widths), calls, context)
    require([tensor(t) for t in fn.type.results] == [site.result(n) for n in widths],
            "expected Q, K, V results of type tensor<frame...xchannelsxi32>")
    require(ops and ops[-1].operation.name == "func.return", "missing func.return")
    ret = ops.pop()
    require(not len(ret.attributes), "unsupported return attributes")
    return module, site, args, ops, list(ret.operands)


def check_dot(op, lhs, rhs, site, width):
    require(op.operation.name == "stablehlo.dot_general" and list(op.operands) == [lhs, rhs],
            "expected dot_general with the activation and weight in that order")
    require(tensor(op.result.type) == site.result(width), "unexpected dot result")
    require(set(op.attributes) == {"dot_dimension_numbers", "precision_config"},
            "expected explicit default precision, no algorithm or other attributes")
    config = op.attributes["precision_config"]
    require(len(config) == 2 and all(str(x) == "#stablehlo<precision DEFAULT>" for x in config),
            "only [DEFAULT, DEFAULT] precision is supported")
    dims = stablehlo.DotDimensionNumbers(op.attributes["dot_dimension_numbers"])
    require(not list(dims.lhs_batching_dimensions) and not list(dims.rhs_batching_dimensions)
            and list(dims.lhs_contracting_dimensions) == [len(site.frame)]
            and list(dims.rhs_contracting_dimensions) == [1],
            "expected only the final activation and weight axes to contract")


def source(text, function):
    with make_ir_context():
        _, site, args, dots, outputs = select(text, function)
        require(len(dots) == 3, "expected exactly three source dots")
        for dot, w, width, out in zip(dots, args[1:], site.widths, outputs, strict=True):
            check_dot(dot, args[0], w, site, width)
            require(out == dot.result, "source must return Q, K, V in order")
        return site


def target(text, function, site):
    with make_ir_context():
        _, actual, args, ops, outputs = select(text, function)
        require(actual == site, "module context or selected function signature changed")
        require(len(ops) == 5, "expected concatenate, dot_general and three slices")
        concat, dot, *slices = ops
        total = sum(site.widths)
        require(concat.operation.name == "stablehlo.concatenate" and
                list(concat.operands) == args[1:] and set(concat.attributes) == {"dimension"} and
                concat.attributes["dimension"].value == 0 and
                tensor(concat.result.type) == ([total, site.depth], "i8"),
                "expected leading-axis concatenate of Q, K, V in argument order")
        check_dot(dot, args[0], concat.result, site, total)
        starts = []
        remaining = list(slices)
        for out, width in zip(outputs, site.widths, strict=True):
            # Return order, not textual operation order, determines the port.
            matches = [op for op in remaining if op.operation.name == "stablehlo.slice" and
                       op.result == out]
            require(len(matches) == 1, "expected three distinct slice results")
            op = matches[0]
            remaining.remove(op)
            require(list(op.operands) == [dot.result] and
                    set(op.attributes) == {"start_indices", "limit_indices", "strides"},
                    "expected simple slices of the packed dot")
            start = list(op.attributes["start_indices"])
            limit = list(op.attributes["limit_indices"])
            stride = list(op.attributes["strides"])
            rank = len(site.frame) + 1
            require(start[:-1] == [0] * (rank - 1) and limit[:-1] == list(site.frame) and
                    stride == [1] * rank and 0 <= start[-1] < limit[-1] <= total and
                    limit[-1] - start[-1] == width and tensor(out.type) == site.result(width),
                    "expected unit-stride channel slices preserving the entire frame")
            starts.append(start[-1])
        return tuple(starts)
