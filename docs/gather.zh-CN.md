# 消除激活 Gather，同时验证权重打包

[English](gather.md) · [命令行工具](../tools/fuse_gather.py) · [小型原图](../examples/gather/source.mlir) · [复现 Qwen 的 168 个投影](qwen-gather.zh-CN.md)

有些面向特定 CPU 的图会在多个整数投影之前重排激活的最后一维。在使用有符号字节乘法和精确 i32 累加的后端上，可以把这次重排移到离线权重打包阶段。改写会改变参数接口，工具会同时检查**序列化后的程序和实际传入的权重字节**。

## 无需下载模型

使用 Python 3.13、`lean-toolchain` 指定的 Lean 和新的输出目录。

```sh
lake build
python -m pip install --only-binary=:all: -r requirements-iree.txt
python tools/replay_gather.py --backend both --out gather-run
python tools/fuse_gather.py gather-run/source.mlir --weights gather-run/weights.npz \
  --inputs gather-run/inputs.npz --backend both --out gather-checked
lake env lean gather-checked/certificate.lean
python tools/fuse_gather.py gather-run/source.mlir --weights gather-run/weights.npz \
  --candidate gather-checked --check
```

示例用 StableHLO 解释器、XLA、IREE 和独立的 i64 参考计算核对三循环置换。两个错误候选的代码、类型和形状都正确，可以直接重放拒绝证书。

```sh
status=0
python tools/fuse_gather.py gather-run/source.mlir --weights gather-run/weights.npz \
  --candidate gather-run/stale --emit-lean > gather-run/refused.lean || status=$?
test "$status" = 1
lake env lean gather-run/refused.lean
```

| 错误候选 | 区分输入 | 原结果 | 错误结果 |
| --- | --- | ---: | ---: |
| `stale` 沿用重排前的行字节 | 全部 128，仅 K 下标 1 为 129，零点 128 | 1 | 2 |
| `wrong_sum` 一项预计算和偏大 1 | 全部 128，零点 127 | 10 | 11 |

## 接自己的投影

参考 [JAX 生成器](../tools/gather_gate.py)的单函数 `@main`。接受 StableHLO 文本、普通 MLIR 字节码和 `jax.export` 导出的可移植模块。完整 JAX 序列化包还包含调用约定，不在支持范围内。

* 输入为正静态形状的 `ui8[B,M,K]`、标量 `ui8` 零点和一个或多个 `i8[N_i,K]` 矩阵。按参数顺序以 `w0`、`w1` 等键存入 `weights.npz`。ONNX 的 `[K,N_i]` 权重需要先转置，权重零点必须都是 0。
* 分支共享一次沿 K 的 i32 常量置换 Gather，激活转 i16 后减 128，再转 i8。各分支执行有符号点积，返回 i32，并加上零点修正项。权重按 K 维求和。点积统一使用两个 DEFAULT 或统一省略精度，改写保留此区别。拒绝显式算法、分片和模式外的路径。
* 新接口保留**未重排**的激活和零点，后接 `packed.npz` 中的 `bank: i8[sum(N_i),K]`、`sums: i32[sum(N_i)]`。一次点积与修正后连续切片，各输出端口顺序及 `i32[B,M,N_i]` 类型不变。
* `--candidate DIR` 读取与输入容器匹配的 `optimized.mlir`、`optimized.mlirbc` 或 `optimized.stablehlo` 以及 `packed.npz`，重新验证，不采信已有报告或证书。省略此选项则自动提出候选。`--out` 仅在通过检查后发布新目录，`--check` 适合 CI，`--emit-lean` 打印定理。
* `--inputs` 可传入含 `activation` 和 `zero` 的 NPZ。后端可选 `--backend xla`（默认）、`iree` 或 `both`，各结果会与基于原始顺序的 NumPy i64 计算逐字节核对。配合 `--out` 会保存 HLO 或 VMFB。只处理可信文件，编译和执行均未使用沙箱。

JSON 报告写往标准错误。退出码 0 表示满足精确有符号点积契约，1 给出具体权重或行和错误的局部反例，2 表示无效输入、未支持的图或检查失败，3 表示可选的逐对饱和检查失败，4 表示可选的实测结果不一致。拒绝时不会发布目录。每次换权重都要重新检查。

## 检查较窄的 CPU 中间结果

如果后端对每两个相邻乘积的和执行有符号 16 位饱和，可增加 `--pair-guard raw` 或 `--pair-guard centered`。此检查针对**打包后的权重**，要求 K 为偶数，假设每行按 `(0,1), (2,3), …` 配对。两种模式区分行和修正前实际参与乘法的字节。

| 权重 a、b 对应的输入 | 对所有 u8 输入 x、y 都能精确表示的充要条件 | 拒绝时的见证 |
| --- | --- | --- |
| `raw` 直接用 x、y | −128 ≤ a + b ≤ 128 | x = y = 255 |
| `centered` 用 x − 128、y − 128 | a、b 不同时为 −128 | x = y = 0 |

[GatherPair.lean](../StableHLO/GatherPair.lean) 证明两个判据，并将原生扫描结果关联到每行的每一对系数。NumPy 通过计算各乘积的极值独立复核。拒绝时报告行号、端口、K 下标、两个权重、精确和与饱和后的结果。`--emit-lean` 会重放这对系数的溢出见证。

此检查只覆盖上述窄化步骤。实际配对方式、零点补偿、后续累加位宽和后端实现仍需另行确认。默认的 StableHLO 定理假设有符号点积精确。若后端改用原始无符号字节，必须相应修改零点补偿。

## 重排方向和证明范围

设原图读取 `u[p[i]]`，对应系数为 `w[i]`。新权重必须满足 **`v[p[i]] = w[i]`**。当 `p = [1,2,0,3]` 时，`[1,2,3,4]` 应变为 `[3,1,2,4]`。按同一置换正向读取会错误地得到 `[2,3,1,4]`。

```text
Σᵢ (u[p[i]] − z) · w[i]
  = Σₖ (u[k] − z) · v[k]
  = Σₖ (u[k] − 128) · v[k] + (128 − z) · S
S = Σₖ v[k]
```

[Gather.lean](../StableHLO/Gather.lean) 证明置换、切片偏移及两种错误见证。[Projection.lean](../StableHLO/Projection.lean) 在 **1 ≤ K ≤ 65,535** 时保证中间和与修正项都能用 i32 精确表示。两边可使用不同的归约树、次序和零值填充。前提排除了更窄的中间饱和。[四项反例](../examples/gather/Saturation.lean)证明同一打包会让逐对饱和的结果从 6 变成 1140。

[GatherBuffer.lean](../StableHLO/GatherBuffer.lean) 中的 `Request.verify_spec` 证明检查通过意味着所有稠密下标都对应交换序列、每个权重字节放置正确、每个小端有符号行和正确，且访问不越界。内核针对读出的形状、切片和交换序列核验**带前提**的 `Request.Correct` 定理。编译后的 Lean 检查器在实际文件上计算前提，NumPy 再独立核对逆向读取与行和。[小型实例](../tests/Gather.lean)也直接用内核检查了具体数据。

证明从提取后的行和缓冲区语义开始。MLIR 读取、NPZ 解码、Python 调度、原生执行、与 ONNX 的映射以及两个 CPU 编译器仍依赖信任或差分测试。算子规范见 [StableHLO Gather](https://openxla.org/stablehlo/spec#gather)、[ONNX Gather](https://onnx.ai/onnx/operators/onnx__Gather.html) 和 [MatMulInteger](https://onnx.ai/onnx/operators/onnx__MatMulInteger.html)。
