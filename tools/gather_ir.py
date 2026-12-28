"""Read the activation gather, recentering, i32 compensation and result slices.

Match SSA producers backwards, so operation scheduling and shared constants
can differ between text, bytecode and JAX portable export.
"""

from dataclasses import dataclass, replace

import numpy as np

from attention_ir import Container, check_op, parse, static
from check_mlir import make_ir_context, require, stablehlo, tensor


@dataclass(frozen=True)
class Spec:
    container: Container
    frame: tuple
    depth: int
    widths: tuple
    indices: tuple
    precision: str
    metadata: tuple
    observed_starts: tuple | None = None

    @property
    def total(self):
        return sum(self.widths)

    @property
    def starts(self):
        if self.observed_starts is not None:
            return self.observed_starts
        return tuple(sum(self.widths[:i]) for i in range(len(self.widths)))


def validate_op(op):
    if op.operation.name != "stablehlo.gather":
        return check_op(op)
    keys = {"dimension_numbers", "slice_sizes"}
    require(set(op.attributes) in (keys, keys | {"indices_are_sorted"}) and not len(op.regions),
            "unsupported gather attributes")
    if "indices_are_sorted" in op.attributes:
        require(str(op.attributes["indices_are_sorted"]) == "false", "unexpected sorted gather")
    static(op.result)


def read(data, ctx):
    return parse(data, ctx, validate_op=validate_op)


def typed(value, shape, dtype):
    require(tensor(value.type) == (list(shape), dtype), f"expected {shape} x {dtype}")


class SSA:
    """Shared, closed-world SSA walk for standalone projection and diagnostic programs."""
    def __init__(self, data, ctx, read_module=read):
        self.container, self.module, ops = read_module(data, ctx)
        self.fn = self.module.body.operations[0]
        if "arg_attrs" in self.fn.attributes:
            require(all(not len(entry) for entry in self.fn.attributes["arg_attrs"]),
                    "argument annotations are unsupported")
        block = self.fn.body.blocks[0]
        self.args = list(block.arguments)
        self.outputs = list(list(block.operations)[-1].operands)
        require(all(len(op.results) == 1 for op in ops), "expected single-result SSA operations")
        self.ops = {op.result: op for op in ops}
        self.seen = set()

    def metadata(self):
        def attrs(op):
            return tuple((k, str(op.attributes[k])) for k in sorted(op.attributes) if k not in ("function_type", "arg_attrs"))
        return attrs(self.module.operation), attrs(self.fn)

    def op(self, value, name, shape, dtype):
        op = self.ops.get(value)
        require(op is not None and op.operation.name == "stablehlo." + name, f"expected {name} producer")
        typed(value, shape, dtype)
        self.seen.add(value)
        return op

    def done(self):
        require(self.seen == self.ops.keys(), "unexpected operation outside the projection paths")

    def constant(self, x, shape, dtype, number=None):
        op = self.op(x, "constant", shape, dtype)
        value = np.asarray(op.attributes["value"])
        if number is not None:
            require(value.shape == () and int(value) == number, f"expected the scalar {number}")
        return value

    def broadcast(self, x, shape, axes, dtype="i32"):
        op = self.op(x, "broadcast_in_dim", shape, dtype)
        require(list(op.attributes["broadcast_dimensions"]) == axes, f"wrong broadcast axes, expected {axes}")
        return op.operands[0]


class Reader(SSA):
    def __init__(self, data, ctx, read_module=read):
        super().__init__(data, ctx, read_module)
        require(len(self.args) >= 3 and self.outputs, "expected activation, scalar zero point and weights")
        self.x, self.z = self.args[:2]
        shape, dtype = tensor(self.x.type)
        require(len(shape) == 3 and dtype == "ui8" and shape[2] <= 65535, "expected u8[B,M,K], K ≤ 65535")
        typed(self.z, (), "ui8")
        self.frame, self.depth = tuple(shape[:2]), shape[2]
        self.precision = None

    def gather(self, x):
        op = self.op(x, "gather", (*self.frame, self.depth), "ui8")
        dims = stablehlo.GatherDimensionNumbers(op.attributes["dimension_numbers"])
        require(op.operands[0] == self.x and list(op.attributes["slice_sizes"]) == [*self.frame, 1]
                and list(dims.offset_dims) == [0, 1] and list(dims.collapsed_slice_dims) == [2]
                and list(dims.start_index_map) == [2] and dims.index_vector_dim == 1
                and not list(dims.operand_batching_dims) and not list(dims.start_indices_batching_dims),
                "expected one gather along K")
        index = op.operands[1]
        shape = [self.depth, 1]
        typed(index, shape, "i32")
        if index in self.ops and self.ops[index].operation.name == "stablehlo.broadcast_in_dim":
            index = self.broadcast(index, shape, [0])
            shape.pop()
        p = self.constant(index, shape, "i32").reshape(-1)
        require(np.array_equal(np.sort(p), np.arange(self.depth)), "expected a bijection on [0,K)")
        return tuple(p.tolist())

    def recenter(self, signed):
        shape = (*self.frame, self.depth)
        narrow = self.op(signed, "convert", shape, "i8")
        cast, shift = self.op(narrow.operands[0], "subtract", shape, "i16").operands
        self.constant(self.broadcast(shift, shape, [], "i16"), (), "i16", 128)
        return self.op(cast, "convert", shape, "i16").operands[0]

    def row_sums(self, result, weight, width):
        op = self.op(result, "reduce", [width], "i32")
        data, init = op.operands
        widen = self.op(data, "convert", (width, self.depth), "i32")
        require(widen.operands[0] == weight and list(op.attributes["dimensions"]) == [1],
                "expected the sum along K of this weight")
        self.constant(init, (), "i32", 0)
        block = op.regions[0].blocks[0]
        add, ret = block.operations
        require(add.operation.name == "stablehlo.add" and list(add.operands) == list(block.arguments)
                and list(ret.operands) == [add.result], "wrong signed weight sum body")

    def projection(self, out, weight, width, sums=None):
        shape = (*self.frame, width)
        raw, adjust = self.op(out, "add", shape, "i32").operands
        dot = self.op(raw, "dot_general", shape, "i32")
        dims = stablehlo.DotDimensionNumbers(dot.attributes["dot_dimension_numbers"])
        require(dot.operands[1] == weight and list(dims.lhs_contracting_dimensions) == [2]
                and list(dims.rhs_contracting_dimensions) == [1] and not list(dims.lhs_batching_dimensions)
                and not list(dims.rhs_batching_dimensions), "unexpected dot operands or contraction")
        precision = "explicit" if "precision_config" in dot.attributes else "omitted"
        require(self.precision in (None, precision), "inconsistent dot precision")
        self.precision = precision

        if self.frame != (1, 1):
            adjust = self.broadcast(adjust, shape, [0, 1, 2])
        term = self.broadcast(adjust, (1, 1, width), [2])
        factor, total = self.op(term, "multiply", [width], "i32").operands
        sub = self.broadcast(factor, [width], [])
        c, z = self.op(sub, "subtract", (), "i32").operands
        self.constant(c, (), "i32", 128)
        require(self.op(z, "convert", (), "i32").operands[0] == self.z, "wrong zero point")
        if sums is not None:
            require(total == sums, "wrong precomputed sum argument")
        else:
            self.row_sums(total, weight, width)
        return self.recenter(dot.operands[0])

    def source(self):
        weights = self.args[2:]
        require(len(weights) == len(self.outputs), "expected one i32 output per weight")
        common, widths = None, []
        for w, out in zip(weights, self.outputs, strict=True):
            shape, dtype = tensor(w.type)
            require(len(shape) == 2 and shape[1] == self.depth and dtype == "i8", "expected i8[N,K] weights")
            widths.append(shape[0])
            gathered = self.projection(out, w, shape[0])
            require(common is None or common == gathered, "projections do not share one activation gather")
            common = gathered
        indices = self.gather(common)
        self.done()
        return Spec(self.container, self.frame, self.depth, tuple(widths), indices,
                    self.precision, self.metadata())

    def output_slices(self, spec):
        require(self.container == spec.container and self.metadata() == spec.metadata,
                "changed container, target version or metadata")
        require(len(self.args) == 4 and (self.frame, self.depth) == (spec.frame, spec.depth),
                "unexpected packed ABI")
        require(len(self.outputs) == len(spec.widths), "changed number of results")
        weight, sums = self.args[2:]
        typed(weight, (spec.total, spec.depth), "i8")
        typed(sums, (spec.total,), "i32")
        packed, starts = None, []
        for width, out in zip(spec.widths, self.outputs, strict=True):
            op = self.op(out, "slice", (*spec.frame, width), "i32")
            start = list(op.attributes["start_indices"])
            limit = list(op.attributes["limit_indices"])
            require(start[:2] == [0, 0] and limit == [*spec.frame, start[2]+width]
                    and list(op.attributes["strides"]) == [1, 1, 1], "expected full-frame unit-stride slice")
            require(packed is None or op.operands[0] == packed, "slices have different producers")
            packed = op.operands[0]
            starts.append(start[2])
        require(tuple(starts) == spec.starts, "changed output channel order")
        return packed, tuple(starts)

    def target(self, spec):
        packed, starts = self.output_slices(spec)
        weight, sums = self.args[2:]
        require(self.projection(packed, weight, spec.total, sums) == self.x, "target must consume the raw input")
        require(self.precision == spec.precision, "changed dot precision encoding")
        self.done()
        return starts


def inspect(before, after=None):
    with make_ir_context() as ctx:
        spec = Reader(before, ctx).source()
        if after is not None:
            spec = replace(spec, observed_starts=Reader(after, ctx).target(spec))
        return spec
