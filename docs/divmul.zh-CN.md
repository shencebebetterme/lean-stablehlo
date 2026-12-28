# 除法与倒数乘法在什么条件下可以互换？

[English](divmul.md) · [CPU 重放](../tools/replay_divmul.py) · [实测结果](../examples/reciprocal/divmul.json) · [编译 IR](../examples/reciprocal/ir/)

先求倒数再乘法会增加一次中间舍入。元素类型、广播形状和编译时能否确定除数，都会影响可观察结果。

## 复现

使用 Python 3.13。脚本用 JAX 导出真实 StableHLO，把同一份字节交给
jaxlib 解释器、XLA 和 IREE。可选的 ONNX 对照会生成 opset 14 图，保留优化后的文件。无需模型权重。

```sh
lake build
lake env lean examples/reciprocal/Small.lean
python -m pip install --only-binary=:all: -r requirements-minilm.txt -r requirements-iree.txt
python tools/replay_divmul.py --backend both --onnx --out divmul-run
```

请指定不存在的目录。省略 `--out` 时使用临时目录。只跑 XLA 与解释器时可仅安装
`requirements-mlir.txt` 并省略 `--backend both` 和 `--onnx`。

## 动态除数与显式广播

有符号 i32、i64 原图计算 `(1 sdiv d) * x`，对照图改成 `x sdiv d`。
x 和 d 都从 −128 到 127，排除 d = 0，每种位宽 **65,280** 对。
独立的 64 位用例输入 d = 2³⁴ + 1，防止隐式窄化掩盖问题。

| 路径 | 每种位宽与原语义不同的项数 | x = [1,5]、d = [1,2] 的得分 | ArgMax |
| --- | ---: | --- | ---: |
| StableHLO 原图，解释器、XLA、IREE | 0 | [1,0] | 0 |
| 三者显式改用直接除法 | 32,257 | [1,2] | 1 |
| 三者用 select 消除除法 | 0 | [1,0] | 0 |
| ORT 1.24.4 CPU 开启全部优化 | 32,257 | [1,2] | 1 |
| ORT 关闭优化或单独排除 DivMulFusion | 0 | [1,0] | 0 |

[XLA 融合体](../examples/reciprocal/ir/int64_sweep_original_xla.hlo)里仍然有除法和乘法。
[IREE Flow](../examples/reciprocal/ir/int64_sweep_original_iree.flow.mlir) 也保留
`arith.divsi` 和 `arith.muli`。实测优化后的 ONNX 图只剩一层 Div 接 ArgMax。
[ONNX 专项实验](https://github.com/shencebebetterme/lean-quantization/tree/cf2979a6a558f8a35308bed5d4de219afb46fce5/examples/divmul)可进一步检查优化器。

把 1 放入形状 **1×1×1** 的 f32 张量，x = [4,8]、d = [2,4]。
原图输出形状是 [1,1,2]。三个 StableHLO 执行端都保持了[显式广播](../examples/reciprocal/ir/float32_rank_original.mlir)的轴。
实测优化后的 ONNX 和主动删去广播的除法图均返回形状 [2]，两个元素都仍为 2。
标量 1、x = 5、d = 3 时，f32 原图输出 `0x3fd55556`，直接除法为 `0x3fd55555`。

[DivMul.lean](../StableHLO/DivMul.lean) 对任意至少两位的有符号字和非零除数证明，
截断倒数等于 `select(d == 1 or d == -1, d, 0)`。保留原乘法和广播映射，空输出也成立。
若 |d| > 1，直接除法改变结果当且仅当 |x| ≥ |d|。枚举避开除零和 INT_MIN / −1。
证明中的乘法取机器字语义。

## 量化时冻结除数

这次原图先做 **f32 直接除法**，再取最近偶数、截断到范围并转为 i8。
逐一比较 x ∈ [−128,127]、d ∈ [1,127] 的 32,512 组输入，
另对 3、14、30 分别生成标量程序。每张图同时输出 f32 商与整数编码。

| 相对直接除法的差异 | f32 位模式 | i8 字节 |
| --- | ---: | ---: |
| 三者动态传入 d | 0 | 0 |
| 解释器或 IREE 冻结 d | 0 | 0 |
| XLA 冻结 d | 7,886 | 4 |
| 三者冻结 d 并添加优化屏障 | 0 | 0 |
| 三者显式乘以 f32 倒数 | 7,886 | 4 |

**91 / 14** 的 [StableHLO](../examples/reciprocal/ir/q14_frozen.mlir) 写的是除法。
[XLA HLO](../examples/reciprocal/ir/q14_frozen_xla.hlo) 改成乘 0.0714285746，
[IREE Flow](../examples/reciprocal/ir/q14_frozen_iree.flow.mlir) 保留除法。
从 6.5 到稍大的相邻浮点数，整数编码从 6 变成 7。**75 / 30** 则从 2 变成 3。
加上两者对应的负输入，恰好四处。[屏障变体](../examples/reciprocal/ir/q14_barrier.mlir)在本次环境恢复了直接除法。

[Reciprocal.lean](../StableHLO/Reciprocal.lean) 用 2⁻¹⁴⁹ 为单位计算精确整数距离，
证明带偶数平局规则的局部中点检查能推出对每个有限 binary32 位模式的最近舍入。
[三组证书](../examples/reciprocal/Small.lean)覆盖正负两种符号。
网格差异总数、编译结果和 ONNX 对照由实验检查。Lean 没有验证后端实际生成的代码。
请在目标环境复测，包括加屏障后的程序。

参考 [StableHLO divide](https://openxla.org/stablehlo/spec#divide)、
[round_nearest_even](https://openxla.org/stablehlo/spec#round_nearest_even)、
[optimization_barrier](https://openxla.org/stablehlo/spec#optimization_barrier) 与
[ONNX Div](https://onnx.ai/onnx/operators/onnx__Div.html)。
