"""Recognize a closed JAX 0.8.2 StableHLO printer format without importing MLIR.

Only exact matches are admitted. Generate the source template and all sixteen
target dataflows from dimensions. The sign tests come from the matched target,
never from a caller-supplied flag or from the observed payload values.
"""

from itertools import product


def tensor(shape):
    return f"tensor<{shape[0]}x{shape[1]}xi32>"


def template(size, patch, view, wrap=None):
    """One direct graph or one transposed deployment, including every SSA use."""
    scalar = "tensor<i32>"
    inputs = [tensor(size), tensor(patch)] + [scalar] * 4
    args = ", ".join(f"%arg{i}: {ty}" for i, ty in enumerate(inputs))
    returns = ", ".join(f'{tensor(sh)} {{jax.result_info = "result[{i}]"}}'
                        for i, sh in enumerate((size, view)))
    lines = [
        "module @jit_window attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {",
        f"  func.func public @main({args}) -> ({returns}) {{",
    ]
    constants = results = 0

    def literal(value):
        nonlocal constants
        name = "%c" if constants == 0 else f"%c_{constants - 1}"
        constants += 1
        lines.append(f"    {name} = stablehlo.constant dense<{value}> : {scalar}")
        return name

    def emit(expr):
        nonlocal results
        name = f"%{results}"
        results += 1
        lines.append(f"    {name} = stablehlo.{expr}")
        return name

    def start(axis):
        var = f"%arg{axis + 2}"
        if wrap is None or wrap[axis]:
            neg = emit(f"compare  LT, {var}, {literal(0)},  SIGNED : ({scalar}, {scalar}) -> tensor<i1>")
            shifted = emit(f"add {var}, {literal(size[axis % 2])} : {scalar}")
            var = emit(f"select {neg}, {shifted}, {var} : tensor<i1>, {scalar}")
        if wrap is not None:
            var = emit(f"maximum {var}, {literal(0)} : {scalar}")
        return var

    def transpose(var, shape):
        return emit(f"transpose {var}, dims = [1, 0] : ({tensor(shape)}) -> {tensor(shape[::-1])}")

    def update(x, y, u, v, dst, src):
        return emit(f"dynamic_update_slice {x}, {y}, {u}, {v} : "
                    f"({tensor(dst)}, {tensor(src)}, {scalar}, {scalar}) -> {tensor(dst)}")

    def read(z, s, t, src, dst):
        return emit(f"dynamic_slice {z}, {s}, {t}, sizes = [{dst[0]}, {dst[1]}] : "
                    f"({tensor(src)}, {scalar}, {scalar}) -> {tensor(dst)}")

    if wrap is None:
        cache = update("%arg0", "%arg1", start(0), start(1), size, patch)
        result = read(cache, start(2), start(3), size, view)
    else:
        u, v, s, t = map(start, range(4))
        x = transpose("%arg0", size)
        y = transpose("%arg1", patch)
        z = update(x, y, v, u, size[::-1], patch[::-1])
        w = read(z, t, s, size[::-1], view[::-1])
        cache = transpose(z, size[::-1])
        result = transpose(w, view[::-1])
    lines.extend([f"    return {cache}, {result} : {tensor(size)}, {tensor(view)}", "  }", "}", ""])
    return "\n".join(lines)


def recognize(source, target, size, patch, view):
    if source != template(size, patch, view):
        raise ValueError("unsupported source StableHLO or mismatched shapes")
    for wrap in product((True, False), repeat=4):
        if target == template(size, patch, view, wrap):
            return wrap
    raise ValueError("unsupported target StableHLO or mismatched shapes")
