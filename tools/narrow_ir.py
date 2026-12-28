"""Strict SSA readers for an explicit saturating reduction and its i32 census."""

from attention_ir import parse, static
from check_mlir import make_ir_context, require
from gather_ir import Reader, SSA, typed, validate_op


def validate(op):
    if op.operation.name not in {"stablehlo.clamp", "stablehlo.remainder"}:
        return validate_op(op)
    require(not len(op.attributes) and not len(op.regions), "unexpected clamp or remainder attributes")
    static(op.result)


def read(data, ctx):
    return parse(data, ctx, validate_op=validate)


def reduction(graph, value, shape, axis):
    op = graph.op(value, "reduce", shape, "i32")
    data, init = op.operands
    graph.constant(init, (), "i32", 0)
    block = op.regions[0].blocks[0]
    add, ret = block.operations
    require(list(op.attributes["dimensions"]) == [axis] and add.operation.name == "stablehlo.add"
            and list(add.operands) == list(block.arguments) and list(ret.operands) == [add.result],
            "expected i32 addition along the specified axis")
    return data


def limits(op, start, stop, stride):
    require(list(op.attributes["start_indices"]) == list(start) and
            list(op.attributes["limit_indices"]) == list(stop) and
            list(op.attributes["strides"]) == list(stride), "wrong slice window or stride")


def scalar(graph, value, shape, number):
    graph.constant(graph.broadcast(value, shape, []), (), "i32", number)


class Narrow(Reader):
    def lane(self, value, prefix, dtype, offset):
        shape = (*prefix, self.depth // 2)
        convert = self.op(value, "convert", shape, "i32")
        sliced = self.op(convert.operands[0], "slice", shape, dtype)
        limits(sliced, [0] * len(prefix) + [offset], (*prefix, self.depth), [1] * len(prefix) + [2])
        return sliced.operands[0]

    def narrow(self, spec):
        """Read result slices, compensation, reduction, signed-word clamp and both products."""
        result, _ = self.output_slices(spec)
        require(self.depth % 2 == 0, "pair lowering requires an even K")
        weight, sums = self.args[2:]
        n = spec.total
        output = (*self.frame, n)
        shape = (*output, self.depth // 2)

        total, adjust = self.op(result, "subtract", output, "i32").operands
        product = self.broadcast(adjust, output, [2])
        zero, rows = self.op(product, "multiply", (n,), "i32").operands
        widened = self.broadcast(zero, (n,), [])
        require(rows == sums and self.op(widened, "convert", (), "i32").operands[0] == self.z,
                "expected the raw zero point times the row sums")

        terms = reduction(self, total, output, 3)
        words = self.op(terms, "convert", shape, "i32").operands[0]
        clipped = self.op(words, "convert", shape, "i16").operands[0]
        low, pairs, high = self.op(clipped, "clamp", shape, "i32").operands
        scalar(self, low, shape, -32768)
        scalar(self, high, shape, 32767)

        common = None
        for offset, part in enumerate(self.op(pairs, "add", shape, "i32").operands):
            x, w = self.op(part, "multiply", shape, "i32").operands
            a = self.lane(self.broadcast(x, shape, [0, 1, 3]), self.frame, "ui8", offset)
            b = self.lane(self.broadcast(w, shape, [2, 3]), (n,), "i8", offset)
            require(weight == b and (common is None or common == a), "changed lane inputs")
            common = a
        layout = "packed" if common == self.x else "ordered"
        if layout == "ordered":
            require(self.gather(common) == spec.indices, "wrong activation permutation")
        self.done()
        return layout


def inspect(data, spec):
    with make_ir_context() as ctx:
        return Narrow(data, ctx, read).narrow(spec)


def probe_rows(k):
    return 2 + (k + 507) // 508


def inspect_decoder(data, spec):
    """No operand except the projection result may enter the decoder."""
    with make_ir_context() as ctx:
        graph = SSA(data, ctx, read)
        rows, n = probe_rows(spec.depth), spec.total
        require(spec.depth % 2 == 0 and spec.frame == (1, rows), "wrong census frame")
        require(graph.container == spec.container and len(graph.args) == len(graph.outputs) == 1,
                "wrong census container or arity")
        shape = (1, rows, n)
        typed(graph.args[0], shape, "i32")
        tiles = reduction(graph, graph.outputs[0], (1, n), 1)
        op = graph.op(tiles, "slice", (1, rows - 2, n), "i32")
        limits(op, (0, 2, 0), shape, (1, 1, 1))
        diff, base = graph.op(op.operands[0], "remainder", shape, "i32").operands
        scalar(graph, base, shape, 255)
        bump, doubled = graph.op(diff, "subtract", shape, "i32").operands
        scalar(graph, bump, shape, 510)
        two, residual = graph.op(doubled, "multiply", shape, "i32").operands
        scalar(graph, two, shape, 2)
        original, divisor = graph.op(residual, "remainder", shape, "i32").operands
        scalar(graph, divisor, shape, 255)
        require(original == graph.args[0], "decoder must consume the supplied i32 output")
        graph.done()
