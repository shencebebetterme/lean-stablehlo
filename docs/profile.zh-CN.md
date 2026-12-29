# 部署范围内的每个形状都能通过导出约束吗？

[English](profile.md)

[JAX 示例](../tools/profile_export.py)把形状为 `[b, 4*k]` 的矩阵重排成
`[b, k, 4]`，广播相加 `[1, 1, 4]` 的偏置，沿第 1 轴切出前两个块，
得到 `[b, 2, 4]`。导出约束是 `1 ≤ b ≤ 3` 和 `2 ≤ k ≤ 5`。
只保留宽度的上下界 8 和 20 会多放进 **27 个形状**。例如 `[1,9]`
就无法通过整除检查。

## 离线验证

只需 Python 3 标准库和本地 Lean 工具链。此模式信任 JSON 中声明的源约束。

```sh
lake build
p=examples/profile
python3 tools/check_profile.py "$p/aligned.json"
python3 tools/check_profile.py --emit-lean "$p/aligned.json" > /tmp/Aligned.lean
python3 tools/check_profile.py --verify-lean /tmp/Aligned.lean "$p/aligned.json"
python3 tools/check_profile.py --verify-lean "$p/dense.lean" "$p/dense.json"  # 退出码 1
python3 tests/test_profile.py
```

## 核对真实导出

使用 Python 3.13 安装锁定依赖，核验包含 MLIR 摘要的[通过证书](../examples/profile/aligned-mlir.lean)
和[反例证书](../examples/profile/dense-mlir.lean)。

```sh
python3 -m pip install -r requirements-mlir.txt
export JAX_PLATFORMS=cpu
p=examples/profile
python3 tools/profile_export.py > /tmp/export.mlir
cmp /tmp/export.mlir "$p/export.mlir"
python3 tools/check_profile.py --mlir /tmp/export.mlir --verify-lean "$p/aligned-mlir.lean" "$p/aligned.json"
python3 tools/check_profile.py --mlir /tmp/export.mlir --verify-lean "$p/dense-mlir.lean" "$p/dense.json"  # 退出码 1
python3 tests/profile_differential.py
```

| 退出码 | 标准输出 JSON | 指定 `--emit-lean` 时 |
|---|---|---|
| 0 | `preserved` 和形状数 | 整个网格通过的证明 |
| 1 | `rejected`、失败形状和原因 | 反例、失败条件及全称命题不成立的证明 |
| 2 | 无结论，诊断写入标准错误 | 无证书 |

反例证书核验成功仍返回 1。`--verify-lean FILE` 将文件当作数据，与重新生成的完整证明逐字节比较。
通过比较后只把重新生成的证明交给 Lean，任何警告均按错误处理。请求、MLIR 或证书多一个换行，
或混用离线与 MLIR 模式，都会报 `certificate mismatch` 并返回 2。无效请求和变异图可能提前报错，
退出码同样是 2。

解析和计算 SHA-256 使用同一份输入字节。证书头与 JSON 报告中的摘要由**外部验证器**核对。
Lean 内核验证具体的算术命题。直接用 Lean 打开外来的证书会略过原始输入检查，还可能执行其中的任意命令。
请使用 `--verify-lean`。摘要只用来核对输入对应关系，不能证明文件来源。

## 输入和证明

请求要求四个字段，拒绝多余键与重复键。每个整数及两条轴的端点均须在有符号 i32 的非负范围内。

* `batch` 和 `width` 各自包含 `first`、正数 `step` 和 `steps`。
  取值是 `first + step * index`，索引从 0 到 `steps` **含两端**。
  步数为零时只有一个值。两条轴独立变化。
* `source` 包含正数 `max_batch`、`min_blocks`、`max_blocks`、块宽 `block` (C)、
  偏置宽度 `bias` (D) 和切片行数 `rows` (R)。输入宽度必须是范围内正整数 k 的 C 倍。
* `target` 包含部署端的 `block`、`bias`、`rows`。它须接受原偏置类型且输出形状相同。
  其他等价改写可能不符合这个保守的接口约定。

[Request.iff_probes](../StableHLO/Profile.lean)证明只要检查左下角、下一个宽度（若有）以及右上角。
若前两个宽度都是 C 的倍数，步长也能被 C 整除。batch 和商的范围由单调性保证。
最大的离线测试包含 99,999,999,000,000,000 对索引。

`Request.iff_executes` 证明整个网格的检查等价于有符号比较和形状推导成功。
`Layout.output` 核对重排元素数、偏置输入类型、广播可行性和切片上限后返回输出形状。
输入和输出类型共同推出布局相同。`Request.same_reads` 证明对每一个输出坐标 `(n,r,c)`，
下面两套公式得到相同的读地址，且都在界内。

| 操作数 | 源图的重排视图 | 部署端直接寻址 |
|---|---|---|
| 矩阵 | `(n * (width / C) + r) * C + c` | `n * width + (r * C + c)` |
| 偏置 | D = 1 时为 0，否则为 c | `c % D` |

两类证书都证明索引对数量、网格结论及其在操作语义下的结果。通过证书另证读地址相等且不越界。
反例证书另证失败形状属于网格、具体失败条件及该形状执行检查失败。
`python3 scripts/replay.py` 用 Nanoda 独立复验库定理与重新生成的离线证书。

## 导入、实测与可信边界

[读取器](../tools/profile_export.py)支持 JAX 0.8.2 的一个封闭模板族。它先验证 MLIR，从类型读取 C、D、R，
再从公开入口每个 `@shape_assertion` 追溯有符号比较、整数常量、矩阵维度、商和余数。
C = 1 时，JAX 会省略恒真的余数检查。范围取自计算图，不依赖报错文字。
读取器还会重导 JAX 模块，比对去掉调试位置的完整通用 MLIR，包括辅助函数、调用传参、重排、广播、加法和切片。
即使语义相同，生成方式变化也可能被拒绝。

主示例的 105 个形状中，JAX 拒绝 93 个，其余 12 个输出与 NumPy 逐项相同。
另外两个导出覆盖 C = 8 且偏置宽度为 1，以及 C = 1。三个导出合计 16 个输出吻合、102 个形状被拒绝。
差分测试重放全部 118 份具体证明，另拒绝了 14 个通过 MLIR 结构验证的变异图，包括断言增删、
错误数据流和辅助函数改写。JAX 调用包含主机端检查，未单独验证后端 `shape_assertion` 的实现。

需要信任 JSON 和 MLIR 读取器、摘要比较、模板与模型的对应关系、JAX 导出器，以及部署端确实执行给定网格和布局。
目标输入是布局描述，工具没有读取实际部署二进制。证明使用数学自然数和整数，未覆盖机器溢出、内存限制、
代码生成、浮点数值及任意动态图。
