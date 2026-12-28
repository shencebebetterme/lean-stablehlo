# Which way can a compiler rewrite a division?

[简体中文](divmul.zh-CN.md) · [CPU replay](../tools/replay_divmul.py) · [Measured outputs](../examples/reciprocal/divmul.json) · [IR](../examples/reciprocal/ir/)

A reciprocal product has an intermediate rounding step. The observable
result depends on the element type, on broadcasting and on which operand
the compiler knows at compile time.

## Reproduce on CPU

Use Python 3.13. The script lowers JAX functions, saves their StableHLO and
sends the same bytes to the jaxlib interpreter, XLA and IREE. It optionally
creates analogous ONNX opset 14 graphs and saves each optimized graph.
No weights or data downloads are needed.

```sh
lake build
lake env lean examples/reciprocal/Small.lean
python -m pip install --only-binary=:all: -r requirements-minilm.txt -r requirements-iree.txt
python tools/replay_divmul.py --backend both --onnx --out divmul-run
```

The destination must be new. Without `--out` the script uses a temporary
directory. For XLA and the interpreter alone, install `requirements-mlir.txt`
and omit both `--backend both` and `--onnx`.

## Dynamic divisors and explicit rank

For signed i32 and i64 the source is `(1 sdiv d) * x`. The deliberately
changed graph computes `x sdiv d`. We vary both inputs from −128 through
127, skipping d = 0, with **65,280** pairs at each width. A separate
64-bit case supplies d = 2³⁴ + 1 to catch input narrowing.

| Execution | Changes from source per width | Scores for x = [1,5], d = [1,2] | Argmax |
| --- | ---: | --- | ---: |
| StableHLO source on interpreter, XLA, IREE | 0 | [1,0] | 0 |
| Explicit direct divide on all three | 32,257 | [1,2] | 1 |
| Divide-free select on all three | 0 | [1,0] | 0 |
| ORT 1.24.4 CPU, all optimizations | 32,257 | [1,2] | 1 |
| ORT off or excluding DivMulFusion | 0 | [1,0] | 0 |

The [XLA fusion](../examples/reciprocal/ir/int64_sweep_original_xla.hlo)
contains both divide and multiply. [IREE Flow](../examples/reciprocal/ir/int64_sweep_original_iree.flow.mlir)
has `arith.divsi` and `arith.muli`. The optimized ONNX graph in this run
has a single Div feeding ArgMax. The [multi-release ONNX study](https://github.com/shencebebetterme/lean-quantization/tree/cf2979a6a558f8a35308bed5d4de219afb46fce5/examples/divmul)
explores the optimizer separately.

For a **1×1×1** tensor of ones and vectors x = [4,8], d = [2,4],
the original f32 shape is [1,1,2]. [Explicit StableHLO broadcasts](../examples/reciprocal/ir/float32_rank_original.mlir)
keep this rank on all three engines. The optimized ONNX control and the
deliberately unexpanded divide returned [2] as the shape. Both values
remain 2. With rank-zero one, x = 5 and d = 3, the f32 source returns
`0x3fd55556` and direct divide returns `0x3fd55555`.

[DivMul.lean](../StableHLO/DivMul.lean) proves the truncating reciprocal
equals `select(d == 1 or d == -1, d, 0)` for every nonzero signed divisor
of width at least two. Keep the multiplication and the original broadcast
maps. This also covers empty outputs. For |d| > 1, a direct divide changes
the result exactly when |x| ≥ |d|. The sweep avoids division by zero and
INT_MIN / −1. The proof treats multiplication as a word operation.

## Frozen divisors during quantization

Now the source is **direct f32 division** followed by ties-to-even,
clipping and conversion to i8. We test all 32,512 combinations
x ∈ [−128,127], d ∈ [1,127], plus separate scalar programs for 3, 14
and 30. Each module returns the f32 quotient alongside the code.

| Observed differences from direct division | f32 bit patterns | i8 codes |
| --- | ---: | ---: |
| Dynamic d, all three engines | 0 | 0 |
| Frozen d, interpreter or IREE | 0 | 0 |
| Frozen d, XLA | 7,886 | 4 |
| Frozen d behind an optimization barrier, all three | 0 | 0 |
| Explicit multiplication by f32 reciprocal, all three | 7,886 | 4 |

At **91 / 14**, [StableHLO](../examples/reciprocal/ir/q14_frozen.mlir)
divides. [XLA HLO](../examples/reciprocal/ir/q14_frozen_xla.hlo) multiplies
by 0.0714285746 and [IREE Flow](../examples/reciprocal/ir/q14_frozen_iree.flow.mlir)
retains division. The f32 result moves from 6.5 to its next higher neighbor,
so code 6 becomes 7. At **75 / 30**, 2 becomes 3. Their negative counterparts
complete the four changes. The [barrier variant](../examples/reciprocal/ir/q14_barrier.mlir)
gave direct division on this build.

[Reciprocal.lean](../StableHLO/Reciprocal.lean) uses exact integer distances
in units of 2⁻¹⁴⁹. It proves that a finite midpoint check with even tie
breaking implies nearest rounding against every finite binary32 word.
[Three checked witnesses](../examples/reciprocal/Small.lean) cover both
signs. The aggregate grid counts, compiler behavior and ONNX comparison
are executable tests. The theorem makes no promise about the code a
backend emits. Recheck every target, including any proposed barrier.

Reference semantics come from [StableHLO divide](https://openxla.org/stablehlo/spec#divide),
[round_nearest_even](https://openxla.org/stablehlo/spec#round_nearest_even),
[optimization_barrier](https://openxla.org/stablehlo/spec#optimization_barrier)
and [ONNX Div](https://onnx.ai/onnx/operators/onnx__Div.html).
