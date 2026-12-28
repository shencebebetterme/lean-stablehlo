"""Extract the two small GQA programs supported by the Lean checker."""

from dataclasses import dataclass

from check_mlir import ir, make_ir_context, require, stablehlo, tensor, validate_attributes


@dataclass(frozen=True)
class Site:
    family: str
    batch: int
    heads: int
    groups: int
    dimensions: tuple[int, int, int]  # capacity, width, step or rows, depth, columns
    dtype: str
    metadata: tuple

    def fields(self):
        return (self.batch, self.heads, self.groups, *self.dimensions)


def rank4(value):
    shape, dtype = tensor(value.type)
    require(len(shape) == 4 and min(shape) > 0, "expected positive static rank-four operands")
    require(dtype in {"i8", "i32", "bf16", "f16", "f32"}, "unsupported GQA element type")
    return shape, dtype


def parse(text):
    mod = ir.Module.parse(text)
    require(mod.operation.verify(), "MLIR verifier rejected the module")
    body = list(mod.body.operations)
    require(len(body) == 1 and body[0].operation.name == "func.func", "expected one function")
    fn = body[0]
    validate_attributes(mod, fn)
    require(fn.name.value == "main" and len(fn.body.blocks) == 1, "expected single-block @main")
    block = fn.body.blocks[0]
    args, ops = list(block.arguments), list(block.operations)
    require(ops and ops[-1].operation.name == "func.return", "expected func.return")
    ret = ops.pop()
    require(not len(ret.attributes), "unsupported return attributes")
    outputs = list(ret.operands)
    metadata = tuple((k, str(fn.attributes[k])) for k in sorted(fn.attributes))
    if len(args) == 4 and len(outputs) == 2:
        raw, view, fresh, cursor = args
        (b, k, cap, d), dtype = rank4(raw)
        (bv, heads, cv, dv), vt = rank4(view)
        (bx, kx, step, dx), xt = rank4(fresh)
        require((bv, cv, dv, bx, kx, dx) == (b, cap, d, b, k, d) and vt == dtype == xt,
                "inconsistent compact, expanded or update types")
        require(tensor(cursor.type) == ([], "i32"), "expected a scalar i32 cursor")
        require(step <= cap <= 2147483647, "expected step ≤ capacity ≤ INT32_MAX")
        require(heads % k == 0, "query heads must be a multiple of KV heads")
        require([x.type for x in outputs] == [raw.type, view.type], "cache result types differ")
        site = Site("cache", b, k, heads // k, (cap, d, step), dtype, metadata)
    else:
        require(len(args) == 2 and len(outputs) == 1, "expected two dot operands or four cache inputs")
        (b, heads, rows, d), dtype = rank4(args[0])
        (by, k, dy, cols), yt = rank4(args[1])
        require((b, d, dtype) == (by, dy, yt) and heads % k == 0, "inconsistent GQA product types")
        require(tensor(outputs[0].type) == ([b, heads, rows, cols], dtype), "unexpected product result type")
        site = Site("dot", b, k, heads // k, (rows, d, cols), dtype, metadata)
    return mod, site, args, ops, outputs


def expect(op, name, operands, attributes, shape, dtype):
    require(op.operation.name == "stablehlo." + name and list(op.operands) == operands,
            f"expected {name} on the designated SSA values")
    require(set(op.attributes) == set(attributes), f"unexpected {name} attributes")
    require(len(op.results) == 1 and tensor(op.result.type) == (shape, dtype), f"invalid {name} result")


def routing(site, broadcast, reshape, operand):
    (b, k, m, n), dtype = rank4(operand)
    require(broadcast.operation.name == "stablehlo.broadcast_in_dim", "expected a head broadcast")
    dims = list(broadcast.attributes["broadcast_dimensions"])
    require(dims in ([0, 1, 3, 4], [0, 2, 3, 4]), "only insertion beside the head axis is supported")
    grouped = dims[1] == 1
    g = site.groups
    expect(broadcast, "broadcast_in_dim", [operand], ["broadcast_dimensions"],
           [b, k, g, m, n] if grouped else [b, g, k, m, n], dtype)
    expect(reshape, "reshape", [broadcast.result], [], [b, k * g, m, n], dtype)
    return "grouped" if grouped else "tiled"


def cache_ops(ops):
    """Allow JAX's separate literal zero constants and a shared literal zero."""
    zeros, body = [], []
    for op in ops:
        if op.operation.name == "stablehlo.constant":
            expect(op, "constant", [], ["value"], [], "i32")
            require(str(op.attributes["value"]) == "dense<0> : tensor<i32>", "only zero offsets are allowed")
            require(list(op.result.uses), "unused zero literal")
            zeros.append(op.result)
        else:
            body.append(op)
    return zeros, body


def update(op, base, x, cursor, zeros):
    require(op.operation.name == "stablehlo.dynamic_update_slice" and len(op.operands) == 6,
            "expected dynamic_update_slice")
    z0, z1, _, z3 = list(op.operands)[2:]
    require(all(z in zeros for z in (z0, z1, z3)), "cursor must address the time axis")
    expect(op, "dynamic_update_slice", [base, x, z0, z1, cursor, z3], [], *tensor(base.type))


def cache(site, args, ops, outputs, target):
    zeros, body = cache_ops(ops)
    require(len(body) == (4 if target else 3), "unexpected cache operations")
    raw, view, fresh, cursor = args
    compact, broadcast, reshape = body[:3]
    update(compact, raw, fresh, cursor, zeros)
    order = routing(site, broadcast, reshape, fresh if target else compact.result)
    if target:
        update(body[3], view, reshape.result, cursor, zeros)
    require(outputs == [compact.result, body[-1].result], "expected compact and expanded results in order")
    return order


def dot(op, x, y, axis, shape, dtype):
    expect(op, "dot_general", [x, y], ["dot_dimension_numbers", "precision_config"], shape, dtype)
    numbers = stablehlo.DotDimensionNumbers(op.attributes["dot_dimension_numbers"])
    require(list(numbers.lhs_batching_dimensions) == list(numbers.rhs_batching_dimensions) == [0, 1]
            and list(numbers.lhs_contracting_dimensions) == [axis]
            and list(numbers.rhs_contracting_dimensions) == [2], "unexpected GQA dimension numbers")
    config = op.attributes["precision_config"]
    require(len(config) == 2 and all(str(v) == "#stablehlo<precision DEFAULT>" for v in config),
            "only two DEFAULT precision entries are allowed")


def exchange(op, value, shape, dtype):
    expect(op, "transpose", [value], ["permutation"], shape, dtype)
    require(list(op.attributes["permutation"]) == [0, 2, 1, 3, 4], "expected group and head exchange")


def product(site, args, ops, outputs, target):
    x, y = args
    b, k, g, m, d, n = site.fields()
    dtype = site.dtype
    out = [b, k * g, m, n]
    require(len(ops) in ((3, 5) if target else (3,)), "unexpected GQA product operations")
    if not target:
        order = routing(site, ops[0], ops[1], y)
        dot(ops[2], x, ops[1].result, 3, out, dtype)
    else:
        order = "tiled" if len(ops) == 5 else "grouped"
        pair = [g, k] if order == "tiled" else [k, g]
        expect(ops[0], "reshape", [x], [], [b, *pair, m, d], dtype)
        if order == "tiled":
            exchange(ops[1], ops[0].result, [b, k, g, m, d], dtype)
            dot(ops[2], ops[1].result, y, 4, [b, k, g, m, n], dtype)
            exchange(ops[3], ops[2].result, [b, g, k, m, n], dtype)
        else:
            dot(ops[1], ops[0].result, y, 4, [b, k, g, m, n], dtype)
        expect(ops[-1], "reshape", [ops[-2].result], [], out, dtype)
    require(outputs == [ops[-1].result], "wrong returned product")
    return order


def extract(text, source=None):
    with make_ir_context():
        _, site, args, ops, outputs = parse(text)
        if source is not None:
            require(site == source, "entry signature or metadata changed")
        inspect = cache if site.family == "cache" else product
        order = inspect(site, args, ops, outputs, source is not None)
        if source is None:
            require(order == "grouped", "expected a grouped source, found a tiled broadcast")
        return site, order
