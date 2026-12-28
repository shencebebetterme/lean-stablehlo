"""StableHLO containers and the static pure-function boundary for attention."""

from dataclasses import dataclass
from io import BytesIO
import re

from check_mlir import ir, require, stablehlo, tensor, validate_attributes


MAGIC = b"ML\xefR"
PURE = {
    "add", "subtract", "multiply", "divide", "maximum", "minimum", "exponential",
    "convert", "reshape", "negate", "sqrt", "rsqrt", "tanh", "log", "abs", "select",
    "sine", "cosine", "and", "or", "xor", "not", "is_finite", "return",
}
ATTRIBUTES = {
    "broadcast_in_dim": {"broadcast_dimensions"},
    "transpose": {"permutation"},
    "reduce": {"dimensions"},
    "constant": {"value"},
    "concatenate": {"dimension"},
    "slice": {"start_indices", "limit_indices", "strides"},
    "iota": {"iota_dimension"},
    "compare": {"comparison_direction", "compare_type"},
}


@dataclass(frozen=True)
class Container:
    kind: str
    version: str | None = None

    @property
    def suffix(self):
        return {"text": "mlir", "bytecode": "mlirbc", "portable": "stablehlo"}[self.kind]

    @classmethod
    def detect(cls, data):
        require(isinstance(data, bytes) and data, "expected a nonempty MLIR module")
        if not data.startswith(MAGIC):
            data.decode("utf-8")
            return cls("text")
        # Pinned MLIR writes a one-byte version, then a NUL-terminated
        # producer string. Do not accidentally turn a portable file into raw MLIR.
        require(len(data) >= 7 and data[4] & 1, "unsupported MLIR bytecode header")
        producer, sep, _ = data[5:128].partition(b"\0")
        require(sep and producer, "missing bytecode producer")
        portable = re.fullmatch(rb"StableHLO_v([0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3})", producer)
        if portable:
            version = portable[1].decode("ascii")
            require(tuple(map(int, version.split("."))) <= tuple(map(int, stablehlo.get_current_version().split("."))),
                    "future StableHLO portable version")
            return cls("portable", version)
        require(producer.startswith(b"MLIR"), "unsupported bytecode producer")
        return cls("bytecode")

    def encode(self, module):
        """Portable serialization can mutate its module. Verify the bytes separately."""
        if self.kind == "text":
            return str(module).encode("utf-8")
        if self.kind == "bytecode":
            buf = BytesIO()
            module.operation.write_bytecode(buf)
            return buf.getvalue()
        return stablehlo.serialize_portable_artifact(module, self.version)


def static(value):
    shape, dtype = tensor(value.type)
    require(all(d > 0 for d in shape), "empty dimensions are outside this pass")
    require(dtype in {"i1", "i8", "i16", "i32", "i64", "ui8", "f16", "bf16", "f32"},
            "unexpected tensor element type")
    return shape, dtype


def check_op(op, nested=False):
    name = op.operation.name
    require(name.startswith("stablehlo."), f"unsupported context operation {name}")
    code = name.removeprefix("stablehlo.")
    for item in op.results:
        static(item)
    keys = set(op.attributes)
    if code == "dot_general":
        require(keys in ({"dot_dimension_numbers"}, {"dot_dimension_numbers", "precision_config"}),
                "unsupported dot algorithm or attributes")
        if "precision_config" in keys:
            config = op.attributes["precision_config"]
            require(len(config) == 2 and all(str(v) == "#stablehlo<precision DEFAULT>" for v in config),
                    "expected two DEFAULT precision entries")
    elif code == "compare" and keys == {"comparison_direction"}:
        pass
    else:
        expected = set() if code in PURE else ATTRIBUTES.get(code)
        require(keys == expected, f"unsupported context operation or attributes on {name}")
    if code == "constant":
        require(ir.DenseElementsAttr.isinstance(op.attributes["value"]), "expected an embedded dense constant")
    if code != "reduce":
        require(not len(op.regions), "unsupported nested control flow")
        return
    require(not nested and len(op.regions) == 1 and len(op.regions[0].blocks) == 1,
            "expected a single pure reduction region")
    block = op.regions[0].blocks[0]
    body = list(block.operations)
    require(len(block.arguments) == 2 and len(body) == 2 and
            body[0].operation.name in {"stablehlo.add", "stablehlo.maximum", "stablehlo.minimum"} and
            body[1].operation.name == "stablehlo.return", "unsupported reduction body")
    for arg in block.arguments:
        static(arg)
    for inner in body:
        check_op(inner, nested=True)


def parse(data, ctx, *, validate_op=check_op):
    container = Container.detect(data)
    if container.kind == "portable":
        module = stablehlo.deserialize_portable_artifact(ctx, data)
    else:
        module = ir.Module.parse(data)
    require(module.operation.verify(), "MLIR verification failed")
    functions = list(module.body.operations)
    require(len(functions) == 1 and functions[0].operation.name == "func.func",
            "expected a standalone function")
    fn = functions[0]
    attrs = module.operation.attributes
    key = "jax.uses_shape_polymorphism"
    if key in attrs:
        shape_flag = attrs[key]
        require(ir.BoolAttr.isinstance(shape_flag) and not ir.BoolAttr(shape_flag).value,
                "shape polymorphism is unsupported")
        del attrs[key]
        validate_attributes(module, fn)
        attrs[key] = shape_flag
    else:
        validate_attributes(module, fn)
    require(fn.name.value == "main" and len(fn.body.blocks) == 1, "expected a single-block public @main")
    if "res_attrs" in fn.attributes:
        for attributes in fn.attributes["res_attrs"]:
            for attr in attributes:
                require(ir.StringAttr.isinstance(attr.attr), "expected string result metadata")
    block = fn.body.blocks[0]
    for arg in block.arguments:
        static(arg)
    ops = list(block.operations)
    require(ops and ops[-1].operation.name == "func.return" and not len(ops[-1].attributes),
            "expected a plain func.return")
    for op in ops[:-1]:
        validate_op(op)
    return container, module, ops[:-1]


def context(module, windows):
    """Collapse matched regions to unique typed calls, preserving boundary SSA.

    Custom calls cannot occur in either real program. These markers exist only
    in two throwaway in-memory copies. Generic printing includes all retained
    constants, attributes, types, regions, operand uses and return order.
    """
    for ordinal, window in reversed(list(enumerate(windows))):
        out = window.ops[-1].result
        marker = stablehlo.CustomCallOp(
            [out.type], list(window.inputs), f"checked.region.{ordinal}",
            loc=window.ops[0].location, ip=ir.InsertionPoint(window.ops[0]),
        )
        out.replace_all_uses_with(marker.result)
        for op in reversed(window.ops):
            op.erase()
    require(module.operation.verify(), "invalid skeleton after isolating rewrite regions")
    return module.operation.get_asm(binary=True, print_generic_op_form=True, use_local_scope=True)


def same_context(left, right):
    """Match the two typed skeletons by SSA identity, independent of the printer.

    Both modules are in the same MLIR context. Attribute equality here includes
    the exact dense-element bit patterns, even NaN payloads and signed zero.
    """
    values = {}

    def bind(xs, ys):
        require(len(xs) == len(ys), "context arity changed")
        for x, y in zip(xs, ys, strict=True):
            require(x.type == y.type, "context type changed")
            values[x] = y

    def visit(x, y):
        require(x.name == y.name and not len(x.successors) and not len(y.successors), "context operation changed")
        require(set(x.attributes) == set(y.attributes)
                and all(x.attributes[k] == y.attributes[k] for k in x.attributes), "context attribute changed")
        require([values.get(v) for v in x.operands] == list(y.operands), "context SSA wiring changed")
        require(len(x.regions) == len(y.regions), "context region count changed")
        for a, b in zip(x.regions, y.regions, strict=True):
            require(len(a.blocks) == len(b.blocks) == 1, "context contains multiple blocks")
            c, d = a.blocks[0], b.blocks[0]
            bind(c.arguments, d.arguments)
            require(len(c.operations) == len(d.operations), "context operation count changed")
            for i, j in zip(c.operations, d.operations, strict=True):
                visit(i.operation, j.operation)
        bind(x.results, y.results)

    visit(left.operation, right.operation)
