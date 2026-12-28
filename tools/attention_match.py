"""Recognize source and target SSA regions independently, including JAX's B=1 matmul."""

from dataclasses import dataclass

from check_mlir import require, stablehlo
from gqa_mlir import expect, exchange, rank4, routing


@dataclass(frozen=True)
class Spec:
    rule: str
    dimensions: tuple
    dtype: str
    precision: str | None = None

    @property
    def groups(self):
        return self.dimensions[2]


@dataclass
class Window:
    start: int
    ops: list
    inputs: tuple
    spec: Spec
    layout: str

    def __post_init__(self):
        require(all(len(op.results) == 1 for op in self.ops), "expected single-result region operations")
        internal = [op.result for op in self.ops]
        require(all(x not in internal for x in self.inputs), "cyclic or hidden region input")
        require(all(len(list(x.uses)) == 1 for x in internal[:-1]), "a region temporary escapes or is shared")
        require(list(internal[-1].uses), "dead region result")


def transpose(op, x, dims, shape, dtype):
    expect(op, "transpose", [x], ["permutation"], shape, dtype)
    require(list(op.attributes["permutation"]) == dims, f"expected transpose {dims}")


def check_dot(op, x, y, batch, contract, shape, dtype):
    precision = "precision_config" in op.attributes
    attrs = ["dot_dimension_numbers"] + (["precision_config"] if precision else [])
    expect(op, "dot_general", [x, y], attrs, shape, dtype)
    numbers = stablehlo.DotDimensionNumbers(op.attributes["dot_dimension_numbers"])
    require((list(numbers.lhs_batching_dimensions), list(numbers.rhs_batching_dimensions)) == batch
            and (list(numbers.lhs_contracting_dimensions), list(numbers.rhs_contracting_dimensions)) == contract,
            "unsupported attention dot dimension numbers")
    # Both explicit DEFAULT entries were checked by the module reader.
    return str(op.attributes["precision_config"]) if precision else "omitted"


def source(ops, start, rule):
    broadcast, flat = ops[:2]
    raw = broadcast.operands[0]
    (b, k, m, n), dtype = rank4(raw)
    (_, h, _, _), _ = rank4(flat.result)
    require(h % k == 0, "nonintegral query group size")
    g = h // k
    if rule == "hoist":
        spec = Spec(rule, (b, k, g, m, n), dtype)
        transpose(ops[2], flat.result, [0, 1, 3, 2], [b, h, n, m], dtype)
        inputs = (raw,)
    else:
        single = rule == "matmul"
        x = ops[2].operands[0]
        (bx, hx, rows, depth), xt = rank4(x)
        require((bx, hx, depth, xt) == (b, h, m, dtype), "inconsistent attention dot operands")
        if single:
            require(b == 1, "only batch-one JAX matmul can squeeze the leading dimension")
            squeeze, dot, restore = ops[2:]
            expect(squeeze, "reshape", [x], [], [h, rows, m], dtype)
            precision = check_dot(dot, squeeze.result, flat.result, ([0], [1]), ([2], [2]),
                                  [h, rows, 1, n], dtype)
            transpose(restore, dot.result, [2, 0, 1, 3], [1, h, rows, n], dtype)
        else:
            precision = check_dot(ops[2], x, flat.result, ([0, 1], [0, 1]), ([3], [2]), [b, h, rows, n], dtype)
        inputs = (x, raw)
        spec = Spec(rule, (b, k, g, rows, m, n), dtype, precision)
    layout = routing(spec, broadcast, flat, raw)
    require(layout == "grouped", "a tiled source does not match the grouped-query premise")
    return Window(start, ops, inputs, spec, layout)


def names(ops, i, size):
    return tuple(op.operation.name.removeprefix("stablehlo.") for op in ops[i:i+size])


def discover(ops, stage):
    """Select a complete ordered set of disjoint contiguous source regions."""
    windows = []
    i = 0
    while i + 2 < len(ops):
        prefix = names(ops, i, 3)
        rule = None
        if stage == "hoist" and prefix == ("broadcast_in_dim", "reshape", "transpose"):
            rule = "hoist"
        if stage == "group" and prefix == ("broadcast_in_dim", "reshape", "dot_general"):
            rule = "dot"
        if stage == "group" and names(ops, i, 5) == (
                "broadcast_in_dim", "reshape", "reshape", "dot_general", "transpose"):
            rule = "matmul"
        if rule is None:
            i += 1
            continue
        size = 5 if rule == "matmul" else 3
        windows.append(source(ops[i:i+size], i, rule))
        i += size
    return windows


def target(ops, start, spec):
    """Read the actual target. An interleaved head order is a typed negative case."""
    dtype = spec.dtype
    require(start + 3 <= len(ops), "truncated target region")
    if spec.rule == "hoist":
        region = ops[start:start+3]
        move, broadcast, flat = region
        require(move.operation.name == "stablehlo.transpose", "expected an early transpose")
        x = move.operands[0]
        b, k, g, m, n = spec.dimensions
        require(rank4(x) == ([b, k, m, n], dtype), "changed key input type")
        transpose(move, x, [0, 1, 3, 2], [b, k, n, m], dtype)
        order = routing(spec, broadcast, flat, move.result)
        return Window(start, region, (x,), spec, order)

    tiled = names(ops, start, 2) == ("reshape", "transpose")
    size = 5 if tiled else 3
    region = ops[start:start+size]
    require(len(region) == size and region[0].operation.name == "stablehlo.reshape",
            "expected a split query and a grouped dot")
    dot = region[size // 2]
    require(dot.operation.name == "stablehlo.dot_general", "expected one grouped dot_general")
    x, y = region[0].operands[0], dot.operands[1]
    b, k, g, m, d, n = spec.dimensions
    require(rank4(x) == ([b, k*g, m, d], dtype) and rank4(y) == ([b, k, d, n], dtype),
            "changed grouped operand types")
    pair = [g, k] if tiled else [k, g]
    expect(region[0], "reshape", [x], [], [b, *pair, m, d], dtype)
    if tiled:
        exchange(region[1], region[0].result, [b, k, g, m, d], dtype)
    precision = check_dot(dot, region[size // 2 - 1].result, y, ([0, 1], [0, 1]), ([4], [2]),
                          [b, k, g, m, n], dtype)
    require(precision == spec.precision, "changed precision encoding")
    if tiled:
        exchange(region[3], dot.result, [b, g, k, m, n], dtype)
    expect(region[-1], "reshape", [region[-2].result], [], [b, k*g, m, n], dtype)
    return Window(start, region, (x, y), spec, "tiled" if tiled else "grouped")


def targets(ops, original):
    shift = 0
    result = []
    for window in original:
        verified = target(ops, window.start + shift, window.spec)
        shift += len(verified.ops) - len(window.ops)
        result.append(verified)
    return result
