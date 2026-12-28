"""Strict MLIR recognition for leading-axis shard reductions and their merge trees."""

from dataclasses import dataclass

from check_mlir import ir, make_ir_context, require, tensor, validate_attributes


@dataclass(frozen=True)
class Kind:
    name: str
    input_type: str
    accumulator: str
    operation: str
    identity: int


KINDS = (
    Kind("sumI8", "i8", "i32", "stablehlo.add", 0),
    Kind("maxI32", "i32", "i32", "stablehlo.maximum", -(2**31)),
    Kind("minI32", "i32", "i32", "stablehlo.minimum", 2**31 - 1),
    Kind("anyI1", "i1", "i1", "stablehlo.or", 0),
    Kind("allI1", "i1", "i1", "stablehlo.and", 1),
)


@dataclass
class Source:
    kind: Kind
    inputs: list[list[int]]
    joined: list[int]
    output: list[int]
    axis: int
    dimensions: list[int]
    initial: int

    @property
    def rows(self):
        return [shape[0] for shape in self.inputs]


def parse(text):
    """Require a single-device public function with static tensor signatures."""
    mod = ir.Module.parse(text)
    require(mod.operation.verify(), "MLIR verification failed")
    ops = list(mod.body.operations)
    require(len(ops) == 1 and ops[0].operation.name == "func.func",
            "expected exactly one function")
    fn = ops[0]
    validate_attributes(mod, fn)
    require(fn.name.value == "main" and len(fn.body.blocks) == 1, "expected one @main block")
    block = fn.body.blocks[0]
    args = list(block.arguments)
    require(len(args) >= 2 and len(fn.type.results) == 1,
            "expected at least two inputs and one result")
    body = list(block.operations)
    ret = body.pop()
    require(ret.operation.name == "func.return" and len(ret.operands) == 1
            and not len(ret.attributes), "invalid return")
    return mod, args, body, ret.operands[0]


def signatures(args, out):
    shapes, dtype = zip(*(tensor(v.type) for v in args))
    require(len(set(dtype)) == 1, "mixed shard types")
    require(dtype[0] in {"i1", "i8", "i32"},
            "expected i1, i8 or i32 shards. Floating reductions are not supported")
    output, acc = tensor(out.type)
    require(all(s and s[1:] == output for s in shapes),
            "expected a shared trailing shape equal to the result shape")
    return list(shapes), dtype[0], output, acc


def check_op(op, arity, attrs=(), regions=0):
    name = op.operation.name
    require(len(op.operands) == arity and len(op.results) == 1 and len(op.regions) == regions,
            f"unexpected arity or regions at {name}")
    require(set(op.attributes) == set(attrs), f"unsupported attributes on {name}")


def initial_value(op, dtype):
    check_op(op, 0, ["value"])
    require(tensor(op.results[0].type) == ([], dtype), "expected a scalar initial value")
    value = op.attributes["value"]
    require(ir.DenseIntElementsAttr.isinstance(value) and value.is_splat,
            "expected a dense integer or Boolean constant")
    return int(value.get_splat_value().value)


def check_convert(op):
    check_op(op, 1)
    shape, dtype = tensor(op.operands[0].type)
    require(dtype == "i8" and tensor(op.results[0].type) == (shape, "i32"),
            "only signed i8 to i32 widening is supported")


def reduction(op, output, dtype):
    """Inspect the actual region, including both block arguments and the terminator."""
    check_op(op, 2, ["dimensions"], 1)
    dims = list(op.attributes["dimensions"])
    require(dims == [0], "expected reduction over dimension 0 only")
    require(tensor(op.results[0].type) == (output, dtype), "unexpected reduction result")
    require(len(op.regions[0].blocks) == 1, "expected one reduction block")
    block = op.regions[0].blocks[0]
    args = list(block.arguments)
    body = list(block.operations)
    require(len(body) == len(args) == 2, "expected one binary reducer and its return")
    binary, ret = body
    check_op(binary, 2)
    require(list(binary.operands) == args, "reducer must use both scalar arguments in order")
    require(all(tensor(v.type) == ([], dtype) for v in [*args, binary.results[0]]),
            "mixed reducer types or nonscalar body")
    require(ret.operation.name == "stablehlo.return" and not len(ret.attributes)
            and list(ret.operands) == [binary.results[0]], "unexpected reducer return")
    return binary.operation.name, dims


def source(text: str) -> Source:
    """Recognize concatenate, optional exact widening, a unit, then one reduce."""
    with make_ir_context():
        _mod, args, body, out = parse(text)
        shapes, dtype, output, acc = signatures(args, out)
        ops = {op.operation.name: op for op in body}
        expected = {"stablehlo.concatenate", "stablehlo.constant", "stablehlo.reduce"}
        if dtype == "i8":
            expected.add("stablehlo.convert")
        require(set(ops) == expected and len(body) == len(expected),
                "expected concatenate, optional i8 widening, scalar constant and reduce only")
        cat = ops["stablehlo.concatenate"]
        check_op(cat, len(args), ["dimension"])
        axis = cat.attributes["dimension"].value
        require(axis == 0 and list(cat.operands) == args,
                "concatenate must consume all arguments in order on dimension 0")
        data = cat.results[0]
        joined, joined_type = tensor(data.type)
        require(joined_type == dtype and joined == [sum(s[0] for s in shapes), *output],
                "incorrect concatenated shape or dtype")
        if dtype == "i8":
            cvt = ops["stablehlo.convert"]
            check_convert(cvt)
            require(cvt.operands[0] == data, "widen the concatenated tensor")
            data = cvt.results[0]
        seed = ops["stablehlo.constant"]
        initial = initial_value(seed, acc)
        red = ops["stablehlo.reduce"]
        operation, dims = reduction(red, output, acc)
        require(tensor(data.type) == (joined, acc) and
                list(red.operands) == [data, seed.results[0]] and red.results[0] == out,
                "unexpected source use chain")
        kind = next((k for k in KINDS if (dtype, acc, operation)
                     == (k.input_type, k.accumulator, k.operation)), None)
        require(kind is not None, f"unsupported reduction {operation} on {dtype} into {acc}")
        require(initial == kind.identity, f"{kind.name} requires the unit {kind.identity}")
        if kind.name == "sumI8":
            require(joined[0] <= 2**24, "widened sum exceeds the 2^24 row i32 safety bound")
        return Source(kind, shapes, joined, output, axis, dims, initial)


def target(text: str, src: Source):
    """Recover the actual pointwise merge tree from single-use SSA dependencies.

    Each nonconstant value must be consumed exactly once. A shared constant
    and repeated equal constants are both legal JAX representations.
    """
    with make_ir_context():
        _mod, args, body, out = parse(text)
        kind = src.kind
        require(signatures(args, out) == (src.inputs, kind.input_type, src.output,
                                          kind.accumulator), "target signatures differ")
        leaves = {arg: i for i, arg in enumerate(args)}
        raw, ready = (leaves, {}) if kind.name == "sumI8" else ({}, leaves)
        constants, used, partials = set(), set(), {}
        for op in body:
            name = op.operation.name
            if name == "stablehlo.constant":
                require(initial_value(op, kind.accumulator) == src.initial, "wrong target unit")
                constants.add(op.results[0])
            elif name == "stablehlo.convert":
                check_convert(op)
                require(op.operands[0] in raw, "expected one widening per i8 input")
                ready[op.results[0]] = raw.pop(op.operands[0])
            elif name == "stablehlo.reduce":
                require(reduction(op, src.output, kind.accumulator) ==
                        (kind.operation, src.dimensions), "reducer changed")
                data, seed = op.operands
                require(data in ready and seed in constants, "invalid or repeated shard reduction")
                used.add(seed)
                partials[op.results[0]] = ready.pop(data)
            elif name == kind.operation:
                check_op(op, 2)
                a, b = op.operands
                require(a != b and a in partials and b in partials, "invalid or repeated merge")
                require(tensor(op.results[0].type) == (src.output, kind.accumulator),
                        "wrong pointwise merge type")
                partials[op.results[0]] = (partials.pop(a), partials.pop(b))
            else:
                raise ValueError(f"unexpected target operation {name}")
        require(not raw and not ready and constants == used and list(partials) == [out],
                "expected one reduction per argument and one final merge tree")
        tree = partials[out]
        require(list(arguments(tree)) == list(range(len(args))),
                "merge must preserve the source shard order")
        return tree


def arguments(tree):
    if isinstance(tree, int):
        yield tree
    else:
        yield from arguments(tree[0])
        yield from arguments(tree[1])
