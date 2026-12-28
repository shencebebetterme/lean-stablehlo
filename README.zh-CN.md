# lean-stablehlo

[English](README.md)

这个 Lean 4 项目用来检查编译器改写前后的 StableHLO 布局操作。它回答的是一个可验证的问题。对每个输出位置，两段程序是否总会读取同一个输入位置？

## 消去注意力掩码的一次转置

输入掩码为 `[4096, 4096]`。原程序先广播为 `[4, 32, 4096, 4096]`，再交换 head 与 query 维。改写后直接沿 `[1, 3]` 广播到 `[4, 4096, 32, 4096]`。两条路径在输出位置 `[batch, query, head, key]` 都读取 `[query, key]`。

安装 [Elan](https://github.com/leanprover/elan) 后执行以下命令。

```sh
lake build
.lake/build/bin/shlo-check --limit 0 examples/attention.json
.lake/build/bin/shlo-check --emit-lean examples/attention.json > /tmp/Attention.lean
lake env lean /tmp/Attention.lean
```

第一条检查会报告 `equivalent`，判定方式为 `normalize`。输出空间有 **2,147,483,648** 个位置，检查器在扫描额度为零时就能完成符号证明，无需分配完整张量。之后可用 Lean 内核直接重放证书。少掉一次 IR 转置是否提升实际性能，仍取决于下游编译器和硬件。

## 识别形状一致的错误优化

```sh
.lake/build/bin/shlo-check examples/cycle.json
```

连续两次使用置换 `[1, 2, 0]` 后，形状仍是 `[2, 2, 2]`。但在输出位置 `[0, 1, 0]`，原程序读取输入 `[1, 0, 0]`，直接删除两次转置的程序读取 `[0, 1, 0]`。把输入平铺偏移 4 处设为 1，其余位置设为 0，即可观察差异。检查器按预期返回退出码 1。一般的消去条件是两个置换互逆。

## 检查 JAX 导出的 StableHLO

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-mlir.txt
python tools/check_mlir.py examples/mlir/mask_before.mlir examples/mlir/mask_after.mlir
python tools/check_mlir.py --dump-json examples/mlir/cycle_before.mlir examples/mlir/cycle_after.mlir
scripts/check.sh --all
```

[导入器](tools/check_mlir.py) 使用 MLIR 解析器、校验器和 SSA 依赖，限制为一个静态、单输入、单输出、线性使用的 `@main`。通过 `--dump-json` 可检查输入 Lean 的确切属性。通过 `--emit-lean` 可导出具体等价定理或含坐标的反例定理。

| 退出码 | 结果 | 工程处理 |
| ---: | --- | --- |
| 0 | `equivalent` | 已验证全部输出位置 |
| 1 | `different` | 用给出的坐标与输入偏移复现差异 |
| 2 | `invalid` | 修正输入、形状或不支持的算子 |
| 3 | `unknown` | 预算不足，不能据此接受改写 |

默认扫描上限为 65,536 个位置。纯转置与广播组合可以直接按轴比较。对于混合 `reshape` 的链，若符号融合不足，检查器会逐一验证行主序位置。只通过前缀检查不会被判为等价。

## 证明与测试范围

- [索引模型](StableHLO/Index.lean) 证明任意静态形状的索引与行主序偏移双射，并证明次序与规范的字典序一致。包含标量和零维长。
- [算子](StableHLO/Axes.lean) 涵盖逆置换、置换合成、广播合成和广播与转置融合。
- [判定器](StableHLO/Check.lean) 证明接受结果对任意元素类型和输入张量成立，拒绝时返回可区分两条路径的布尔输入。
- [解释器差分测试](tests/differential.py) 固定种子 `20261228`，默认 192 对模块，142 对等价、50 对有差异。全部反例均用单点输入在 StableHLO 参考解释器复现。另有 JAX CPU 的缩小版掩码测试与三循环反例。
- 模型手工对应 [StableHLO 1.13.5 规范](https://github.com/openxla/stablehlo/blob/v1.13.5/docs/spec.md)。MLIR 与 JSON 解析、属性提取、编译器和设备运行时均不在形式化证明内。量化元数据、动态形状和任意控制流不在检查范围。

仅运行 `scripts/check.sh` 即可用 Lean 4.35.0 与 Python 标准库完成核心构建、定理依赖审计、`leanchecker` 重放和 CLI 测试。
