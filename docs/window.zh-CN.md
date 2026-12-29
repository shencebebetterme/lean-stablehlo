# 缓存转置后，哪些负索引修正可以去掉？

[English](window.md) · [Lean 模型](../StableHLO/Window.lean) · [实测图和证书](../examples/window/)

JAX 程序先用 `dynamic_update_slice` 在缓存中写入矩形块，再用
`dynamic_slice` 从更新后的缓存中读出窗口。程序同时返回整块缓存和读出的窗口。
部署图将两个输入转置，交换行列索引，在转置布局上写入和读取，最后将两个输出转回原布局。
矩阵尺寸固定，四个起点是运行时传入的标量。部署图可以分别保留或去掉各轴上的负索引修正。

## 重复值遮住了哪些错误？

[错误部署的 CPU 记录](../examples/window/omitted.json)中，缓存为 4 × 5，写入块为 3 × 3，
读取窗口为 3 × 2。四个起点依次是写行、写列、读行、读列，取值为
`[-1, 7, 1, -1]`。源图把负的写行索引加上缓存高度，−1 变成 3。
为了放下完整写入块，StableHLO 又把 3 限制到 1。错误部署省去了加法，直接把 −1 截到 0。

| 有效索引或输出 | 源图 | 错误部署 |
|---|---|---|
| 调整后的写入起点 | `[1, 2]` | `[0, 2]` |
| 调整后的读取起点 | `[1, 3]` | `[1, 3]` |
| 缓存 `[0,2]` 的值 | 11 | 11 |
| 缓存 `[0,2]` 的来源 | 原缓存 `[0,2]`，编号 2 | 写入块 `[0,0]`，编号 20 |
| 窗口 `[0,0]` 的来源 | 写入块 `[0,1]`，编号 21 | 写入块 `[1,1]`，编号 24 |

两图分别改变了六个值。由于边缘行和写入块包含重复值，缓存的 20 个输出和窗口的
6 个输出逐个相等。第二次运行把原缓存和写入块的元素按行连续编号，借此识别逻辑输入坐标。结果发现
**缓存有 12 个位置、窗口有 6 个位置来源不同**。这里刻意构造了错误的部署图并用
XLA CPU 执行。两份图各自的运行结果都与 StableHLO 解释器一致。

## 离线复验

使用仓库锁定的 Lean 4.35.0 和 Python 3。默认检查器只依赖 Python 标准库。

```sh
lake build
p=examples/window
out=$(mktemp -d)
python3 -S tools/check_window.py "$p/wrapped.json" --write "$out/Proof.lean"
python3 -S tools/check_window.py "$p/wrapped.json" --verify "$out/Proof.lean"
python3 -S tools/check_window.py "$p/saturated.json" --verify "$p/saturated.lean"
python3 -S tools/check_window.py "$p/omitted.json" --verify "$p/omitted.lean"  # 预期退出码 1
python3 -S tests/test_window.py
```

| 退出码 | 含义 |
|---|---|
| 0 | 两份实测记录各自符合模型，部署图对全部允许的起点都保持结果。 |
| 1 | `negative_start` 给出能区分两图的起点和输出位置。`observation_mismatch` 指出与本图语义不符的值或编号。 |
| 2 | 输入格式或图不受支持、证书错配 `certificate mismatch`、内核复验失败或文件错误。 |

直接检查、`--write` 发证和 `--verify` 复验的退出码规则一致。正确复验拒绝证书仍返回 1。
`--write` 要求新的文件路径。JSON 报告包含起点组合数、实测调用的有效起点、输出个数、
两类差异计数和输入摘要。若错误是 `negative_start`，`detail` 给出反例调用。
实测调用的值与编号都一致时，反例可能使用同一部署范围内的其他起点。

[发证程序](../tools/check_window.py)对同一份输入字节计算摘要和解析。末尾多一个换行就会改变证书，
即使 Lean 记录不变。`--verify` 先逐字节比较，只将重新生成的证明交给
`lean --trust=0`。传入的证明文件按数据处理，直接用 Lean 运行不可信源码可能执行任意命令。
[独立复验脚本](../scripts/replay.py)还用 Nanoda 检查三份重新生成的证书。

## 哪些轴必须保留符号判断？

对长度为 `n` 的轴和长度为 `w ≤ n` 的非空窗口，源图把负起点加上一次 `n`，
再把结果限制在 `[0,n−w]`。转置部署图可选地做相同的负索引修正，
再将负数截到零，交给 StableHLO 处理上界。省略修正会改变有效起点，当且仅当
`w < n` 且 `−n < start < 0`。因此对闭区间 `[lo,hi]`，必须保留符号判断的充要条件是

```text
w < n  且  lo < 0  且  −n < hi
```

错误案例的写行区间为 `[-4,0]`。两个端点都能通过，中间三个整数全都失败。
[Plan.guard_iff](../StableHLO/Window.lean)证明四项判断对全部允许起点、任意输入值以及
两个输出中的每个合法位置都构成充要条件。必要性证明先给写入块打标记，通过完整缓存定位写入起点，
再构造让每个更新后单元格都存储自身坐标的输入，通过读出窗口的第一个元素恢复读取起点。
这里依赖两个输出均可观察。

* `signed32_exact` 和 `Plan.machine` 将 i32 有符号比较、加法、选择与下界处理
  对应到整数模型。未选中的和可以发生回绕，负输入所选中的和在有符号范围内。
* `Plan.probe_iff` 证明对本模型内固定的起点和输出位置，唯一编号能发现任意输入所能暴露的全部差异。
  `sound` 还逐元素推出本次实测输出的来源坐标不越界、编号唯一且取值等于对应的输入值。
  [通过证书](../examples/window/wrapped.lean)将其应用于具体记录。
* `Plan.specialize_iff` 刻画全部 16 种保留策略。`least` 证明合成方案保留的每一项修正
  都是任何正确方案必须保留的。[饱和案例](../examples/window/saturated.lean)可以全部去掉，
  因为写入覆盖整个高度，列起点非负，读行始终被截到零。
* [拒绝证书](../examples/window/omitted.lean)分别验证两份实测记录，反驳整个范围内的等价性，
  指明具体单元格和两个源编号，并证明普通输出值全部相同。若记录本身损坏，只能证明重放失败。

## 重新编译保留最少修正项的方案

在仓库根目录完成 `lake build` 后，用 Python 3.13 和[锁定版本的 CPU 依赖](../requirements-mlir.txt)运行。

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements-mlir.txt
out=$(mktemp -d)
.venv/bin/python tools/capture_window.py --out "$out/records"
.venv/bin/python tools/capture_window.py --specialize "$out/records/omitted.json" --out "$out/fixed"
python3 -S tools/check_window.py "$out/fixed/specialized.json" --verify "$out/fixed/specialized.lean"
.venv/bin/python tests/window_differential.py
```

[编译脚本](../tools/capture_window.py)根据已验证的数值输入重新生成两份图，
确认可以复现源图的实测记录，重放新证书后才写入文件。新 JSON 的 `target.stablehlo`
保存实际部署模块，证书绑定这份新记录。错误策略和修复策略都保留三项符号判断。
修复将判断从写列移回写行。最少只针对该图族内的符号判断数量，未测量运行速度。

[差分套件](../tests/window_differential.py)在 XLA CPU 上遍历下表中的每一种起点组合，
分别运行普通输入和唯一编号输入，并用独立的 NumPy 切片赋值核对两份程序。

| 方案 | 起点组合 | 来源不同 | 来源不同但所有值都相同 |
|---|---:|---:|---:|
| 保留全部修正 | 4,320 | 0 | 0 |
| 饱和 | 3,240 | 0 | 0 |
| 省略写行修正 | 4,320 | 2,592 | 1,944 |
| 修复后 | 4,320 | 0 | 0 |

测试还对照 StableHLO 解释器和 NumPy 核验 374 组边界调用，含 i32 两端极值，
并拒绝 12 份合法但已变异的 IR。另一组矩形输入使用同一组正起点，对所有 16 种策略，
连来源编号也完全吻合。将四个起点区间都放宽到 i32 全范围后，15 种策略不合格。
测试重放全部 16 份 Lean 证书，并在两个引擎上逐一执行返回的反例。
另有 36 份 CPU 记录改变了尺寸、输入值、策略和起点区间，覆盖 1 × 64 和 64 × 1 的缓存。
其中 15 次接受、21 次拒绝，均与独立的逐轴偏移枚举相符。

## 记录格式与可信边界

每份 UTF-8 JSON 对象最多 128 KiB，未知字段和重复字段都会被拒绝。
[离线读取器](../tools/window_ir.py)按 JAX 0.8.2 的封闭图族匹配完整的源图和目标图文本，
包括类型、常量、有符号比较、操作数顺序、转置和返回值。保留策略由目标图推导。
打印格式不同的等价图也可能被拒绝。

| 字段 | 约定 |
|---|---|
| `format`、`backend`、`jax`、`jaxlib` | `jax-window-v1`、`cpu`、`0.8.2`、`0.8.2` |
| `starts`、`intervals` | 上述顺序的四个 i32 有符号起点和四对闭区间端点。每个实测起点都要落在对应区间内。 |
| `original`、`patch` | 非空的矩形 i32 矩阵，每个最多 64 个元素。写入块和读取窗口的每个轴都不能超出缓存尺寸。 |
| `source`、`target` | 都含 `stablehlo`、`words`、`probe`。两次运行都包含 `cache` 和 `view` 矩阵。编号从零开始，先原缓存再写入块，均按行排列。 |

采集、JSON 解码、模板与实际图的对应、摘要比较和部署端对给定范围的执行属于可信边界。
摘要只能绑定字节，不能认证生产者身份。证明限定于此二维动态读写和指定的转置图族，
未覆盖一般图语义、动态尺寸、后端代码生成、内存别名或任意已部署二进制。
