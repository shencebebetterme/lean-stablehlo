# Packing three integer projections

[中文说明](#中文说明) · [Lean semantics](../StableHLO/QKV.lean) · [Arithmetic](../StableHLO/Projection.lean)

In attention, three projections read the same activation. A compiler can
form one wider matrix multiplication. Swapping equal-width query and key
results survives MLIR verification.

## Try the proof gate

From the repository root with [these Python dependencies](../requirements-mlir.txt)
installed, run the following.

```sh
lake build
python tools/fuse_qkv.py examples/mlir/qkv_original.mlir > /tmp/packed.mlir
python tools/fuse_qkv.py examples/mlir/qkv_original.mlir \
    --candidate /tmp/packed.mlir --emit-lean > /tmp/Packed.lean
lake env lean /tmp/Packed.lean
python tools/replay_qkv.py
```

The [source](../examples/mlir/qkv_original.mlir) accepts an
`[16,64,384]` activation and three `[384,384]` signed byte weights. The
[proposal](../examples/mlir/qkv_fused.mlir) concatenates weight rows,
contracts once, and slices the final axis at 0, 384 and 768.
`--function qkv` selects one private callee used directly by `@main`.
The gate compares sibling functions in generic MLIR form and requires
unchanged module and function attributes. Parsing ignores source locations.
The theorem covers the selected function.

```sh
python tools/fuse_qkv.py examples/mlir/qkv_original.mlir \
    --candidate examples/mlir/qkv_swapped.mlir --emit-lean > /tmp/Swap.lean
# Expected exit 1. A proof of inequivalence is available.
lake env lean /tmp/Swap.lean
```

The [negative control](../examples/mlir/qkv_swapped.mlir) exchanges two
return operands. Give the activation and query weight a single 1 at the
origin and set everything else to 0. The query at the origin is 1 in the
source and 0 in this target. A similar witness works for any incorrect
slice start, including overlaps. Both the StableHLO interpreter and XLA CPU
reproduce the witness for all three ports, including unequal widths.

| Exit | Meaning | Standard output | With `--emit-lean` |
| --- | --- | --- | --- |
| 0 | Checked equivalent | Approved MLIR | Positive theorem |
| 1 | Checked difference | Empty | Negative theorem |
| 2 | Unsupported input or failed replay | Empty | Empty |

Reports on standard error identify both texts by SHA-256 after replay.
The importer reparses the **actual emitted MLIR**. Only numeric literals
and closed constructor names enter Lean.

## What is proved

For `X[frame...,D]` and weights `W[c,D]`, the product at row `i`,
channel `j`, depth `k` is `X[i,k] * W[j,k]`. The frame can be empty.
Grouped-query attention may use unequal widths such as 4096, 1024, 1024.
[`pack_concat` and `fused_argument`](../StableHLO/QKV.lean) connect this view to
the library's ranked [concatenate](../StableHLO/Reduction.lean) and
[dot_general](../StableHLO/Dot.lean) models.

For positive static shapes in the fragment, `Request.correct_iff` gives
a necessary and sufficient condition for agreement on **all** arrays.
The three observed starts must be `(0,q,q+k)` for widths `(q,k,v)`.
Both computations may independently reorder products, regroup additions
and insert zero leaves. `Projection.scheduled` proves every product and
intermediate sum fits in signed i32 when `D ≤ 131071`. At 131072,
repeated `(-128) × (-128)` reaches 2³¹. The CPU test also exercises a
sum of 2,147,450,881, which would lose its last unit in float32.

For `D ≤ 65535`, `CorrectAffine` additionally covers the integer result of
[ONNX MatMulInteger](https://onnx.ai/onnx/operators/onnx__MatMulInteger.html)
with u8 activation `U`, scalar u8 zero point `z`, and zero weight
zero points. Compute the signed dot for `X = U - 128`, then add
`(128 - z) * sum(W[j,:])` to channel `j`. The conservative depth bound
protects the correction and final addition. The
[replay](../tools/replay_qkv.py) checks both programs against NumPy int64
at zero points 0, 117 and 255.

## Boundary

The [MLIR importer](../tools/qkv_mlir.py) checks positive static dimensions,
signless `i8` storage interpreted as signed, `i32` results, no batch axes,
one contracting axis on each input, explicit `[DEFAULT, DEFAULT]`
precision, a fixed Q/K/V concatenate order, and unit-stride slices
preserving all frame axes. Other grammars are refused. This specializes
[StableHLO dot_general](https://github.com/openxla/stablehlo/blob/v1.13.5/docs/spec.md#dot_general),
[concatenate](https://github.com/openxla/stablehlo/blob/v1.13.5/docs/spec.md#concatenate)
and [slice](https://github.com/openxla/stablehlo/blob/v1.13.5/docs/spec.md#slice)
indexing. Widened exact products and i32 accumulation are explicit
machine assumptions. Lean does not verify parser fidelity, XLA instruction
selection, the surrounding module, runtime speed, quantizer rounding,
scaling, biases or floating-point attention. The affine theorem applies
when a caller actually uses the stated correction.

## 中文说明

将三组权重沿行拼接，对同一激活执行一次更宽的点积，再从结果末轴切出三段。
宽度可以不同。若分别为 `q,k,v`，在支持的正静态形状内，三段起点为
`(0,q,q+k)` 当且仅当所有输入上都正确。交换等宽的 Q、K 仍可通过 MLIR 类型检查。
在激活和 Q 权重的原点各放一个 1，其余全为 0，错误图首个查询分量从 1 变成 0。

工具重新解析实际候选 MLIR，由 Lean 内核重放证明。退出码 0 输出通过验证的图，
退出码 1 判定不同，退出码 2 表示不支持或核验失败。后两种都不会输出候选图。
加 `--emit-lean` 可导出正例或反例的定理。`--function qkv` 选中主函数直接调用的私有函数，
外围函数的通用 MLIR 表示必须保持一致。

深度不超过 131071 时，允许两边独立重排乘积、改变求和树或插入零。
有符号字节乘积和部分和均可精确存入 i32。再多一项，连续的 `(-128) × (-128)`
就可能达到 2³¹。深度不超过 65535 时，还证明了 u8 激活配标量零点、权重零点全为零的
`MatMulInteger` 修正公式。先用 `U - 128` 执行有符号点积，再对每个通道加
`(128 - z) × 权重行和`。脚本在 XLA CPU、StableHLO 解释器和 NumPy 上核对。

定理覆盖选定的整数投影、切片和上述修正公式，前提是硬件使用精确乘积和 i32 累加。
外围图、MLIR 导入、编译器实现、量化舍入、浮点缩放与注意力、性能收益均在证明范围之外。
