# Lean StableHLO · StableHLO 图改写

核验 StableHLO 图改写和部署形状约束，用具体的反例形状或输入坐标定位错误。

[English](README.md) · [证明模型](docs/model.md) · [命令行与 CI](docs/validator.md) · [Hexagon 论文](https://hexagonmath.org/2612.12393v1) · [BibTeX](#引用) · [LeanFactory](https://github.com/shencebebetterme/LeanFactory/blob/main/README.zh-CN.md)

> **两张图在 XLA CPU 上的 26 个输出值逐一相等，其中 18 个却来自不同的输入位置。**

把 JAX 缓存转置后再写入时，先核对每个输出的来源，再决定能否删掉负索引修正。这份[故意漏掉写行修正的部署图](examples/window/omitted.json)在区间 `[-4, 0]` 的两个端点都能通过。给输入元素逐个编号，就能看出区间内部的错位。

## 缓存值全相同，动态写入也可能错位吗？

在仓库根目录用[指定的 Lean 工具链](lean-toolchain)和 Python 3.10+ 离线核验[保留修正的记录](examples/window/wrapped.json)和反例。这里仅需 Python 标准库。

```sh
lake build StableHLO.Window
p=examples/window
python3 -S tools/check_window.py "$p/wrapped.json" \
  --verify "$p/wrapped.lean"

# 反例，预期退出码 1
python3 -S tools/check_window.py "$p/omitted.json" \
  --verify "$p/omitted.lean"
```

[检查器](tools/check_window.py)对第一份记录返回 0。第二份返回 1，报告 `negative_start`，其中 `word_mismatches` 为 0，`origin_mismatches` 为 18。写入起点为 `[-1, 7]` 时，缓存有 12 处来源变化，读取窗口的 6 处来源全部改变。

| [反例](examples/window/omitted.lean) | 源图 | 部署图 |
|---|---|---|
| 修正并限制到边界后的写入起点 | `[1, 2]` | `[0, 2]` |
| 缓存 `[0, 2]` 的值 | 11 | 11 |
| 该值的来源 | 原缓存 `[0, 2]`，编号 2 | 写入块 `[0, 0]`，编号 20 |

[Lean](StableHLO/Window.lean)核验两份实测结果，证明这次改写无法对所有允许起点和任意输入值保持等价。若返回 1 并报告 `observation_mismatch`，则仅能确认记录与自身模型不符。输入格式、证书或工具错误返回 2。

### 哪个判断必须保留？

[CPU 测试](tests/window_differential.py)遍历了 4,320 种起点组合，其中 2,592 种有来源错位，重复的输入值掩盖了其中 1,944 种。把一项判断从写列移到写行后，4,320 种组合全部通过。

[Lean](StableHLO/Window.lean)证明了在这类固定的二维 i32 图中，对任意输入值，四项符号判断中哪些必须保留。应用证明时，假设采集准确、图与模板完全匹配、部署端遵守声明的有符号区间。

要重新编译并核验这项修正，使用 Python 3.13 和 [JAX CPU 依赖](requirements-mlir.txt)。

```sh
p=examples/window
out=$(mktemp -d)
python3 tools/capture_window.py --specialize "$p/omitted.json" --out "$out"
python3 -S tools/check_window.py "$out/specialized.json" --verify "$out/specialized.lean"
```

[证明与复采](docs/window.zh-CN.md) · [拒绝证书](examples/window/omitted.lean) · [四项都可省略的证明](examples/window/saturated.lean)

## 其他图改写与形状检查

本项目用 Lean 4 检查 StableHLO 图改写与动态形状约束，给出能复现错误的坐标，并能导出由 Lean 内核独立重放的证明。可以比较 JAX 导出的两份 MLIR 或检查算子属性 JSON，也能从一份 MLIR 自动生成并验证点积及卷积的转置消除、广播融合、整数投影合并、激活 Gather 消除、分片归约与分组查询注意力改写。

对部署范围，形状检查器判断所有允许的形状是否都满足导出约束。失败时返回具体形状，通过时可证明模型中的两种布局读取相同的输入元素。

[复验命令与证明](https://github.com/shencebebetterme/LeanFactory/blob/main/PROJECTS.md#lean-stablehlo)

## 部署范围内的每个形状都能通过导出约束吗？

[JAX 导出图](examples/profile/export.mlir)将 `[b, 4*k]` 重排为三维张量，广播相加偏置，再切出前两个块。
宽度 8 和 20 都合法，但保留两端之间的所有整数就会放进 **[1, 9]**，违反整除约束。
[Lean 证明](StableHLO/Profile.lean)只需检查三个点就能判定整个等差网格，
并验证有符号断言、输出形状推导，以及每个输出位置的两种独立寻址公式取值相同且不越界。

```sh
lake build
p=examples/profile
python3 tools/check_profile.py --verify-lean "$p/aligned.lean" "$p/aligned.json"
python3 tools/check_profile.py --verify-lean "$p/dense.lean" "$p/dense.json"  # 预期退出码 1
# 安装 requirements-mlir.txt 后
python3 tools/check_profile.py --mlir "$p/export.mlir" --verify-lean "$p/aligned-mlir.lean" "$p/aligned.json"
```

`--verify-lean` 逐字节核对含原始输入摘要的证书，只执行重新生成的证明，错配退出码为 2。
只传 JSON 时，源约束由调用者保证。指定 `--mlir` 时，读取器追踪真实断言的操作数，再比较完整 JAX 模板。
[CPU 差分测试](tests/profile_differential.py)覆盖三个导出的 118 种形状，还拒绝了 14 份变异图。
证明假设部署端执行给定的形状范围和布局，未覆盖任意动态图或后端数值行为。

[使用方法与边界](docs/profile.zh-CN.md) · [通过证书](examples/profile/aligned-mlir.lean) · [反例证书](examples/profile/dense-mlir.lean)

## 改写 JAX 导出的完整注意力图

[命令行工具](tools/rewrite_attention.py)直接接受 StableHLO 文本、MLIR 字节码或 JAX 导出的可移植模块。
它重新读取实际生成的候选图，对每处改写重放 Lean 证明，还能用 **XLA 和 IREE CPU**
分别编译和比较改写前后的图。示例保留了掩码、softmax 和两次点积。请用 Python 3.13 和新的输出目录。

```sh
lake build
python -m pip install --only-binary=:all: -r requirements-iree.txt
python tools/replay_attention.py --backend both --out attention-run
python tools/rewrite_attention.py attention-run/portable/source.stablehlo \
  --inputs attention-run/inputs.npz --backend both --out attention-optimized
lake env lean attention-optimized/certificate.lean
```

默认先对 **2 个**键头转置，再展开到 **14 个**查询头。
在 Qwen2.5 的 192 次注意力调用中，两个后端各自对照原图，**709,632 个** f32 输出均逐位相同。
可选的分组改写改变了点积的批处理方式。Lean 证明每对输入相同，
但 XLA 实测有 459,531 个输出发生变化，IREE 为 0。另一条提示让 XLA 的首词从 “As” 变为 “I”。

即使是默认的布局改写，重新编译也可能改变下游的浮点行为。
[八项点积反例](docs/attention.zh-CN.md#布局完全等价编译后仍可能改变选择)使 XLA 的最大输出分量下标从 0 变为 1。
传入样本后，工具默认在检测到任何位变化时阻止发布。

[接入自己的图](docs/attention.zh-CN.md) · [重放证书](examples/attention/hoist.lean) · [改写前后的图](examples/attention/) · [Qwen 实测](examples/attention/qwen.json)

## 冻结量化尺度会改变哪些字节？

**91 / 14** 在冻结除数后，XLA 改成乘以舍入后的倒数，最近偶数取整从 6 变成 7。
32,512 组输入中，7,886 个 f32 结果和 **4 个 i8 编码**发生变化。
StableHLO 解释器、IREE 和两条动态尺度路径均保留了直接除法的结果。
[CPU 对照](docs/divmul.zh-CN.md)还覆盖 i32、i64 各 65,280 对输入，并证明可用 select 安全消除整数除法。

在 [Qwen2.5 的 BF16 权重](docs/weights.zh-CN.md)上，同一 XLA 变换改变了
**357,826,560 个字节中的 102 个**。仅替换第 0 层一个系数，首词从 “The” 变为 “To”。
给原投影加上[已证明的 i32 修正量](examples/reciprocal/Byte.lean)，独立复现全部 logits 和 48 个缓存。

## 一对乘积饱和，足以改变首词

Qwen2.5 第 7 层的注意力输出投影含 **401,408 对权重，只有一对有风险**。输入 “How do you pronounce this word?”，单个 i32 从 −15,152 变成 −13,668。两个 CPU 编译器的首词均从 “The” 变成 “To”。在完整 ONNX 图中只替换这一个标量，逐位复现了全部 logits 与 48 个缓存张量。

[逐对饱和改写工具](tools/lower_pairs.py)能拒绝危险的消除，或自动保留原 Gather。无需校准数据，编译后的解码器在 168 个投影中找出 **715 对**风险，修复后 **1,388,544 个**实测 i32 输出全部恢复。这里在图中显式模拟饱和，普通宽点积与参考一致。

[无需权重的示例](docs/census.zh-CN.md) · [Qwen 实测](examples/census/qwen/summary.json) · [重放标量证明](examples/census/Intervention.lean) · [编译产物](examples/census/qwen/)

## 96 处激活 Gather 能否移入权重？

在 **Qwen2.5-0.5B-Instruct INT8** 的全部 24 层上，XLA 和 IREE 分别执行原始与打包后的整数投影。
改写将 **168 次点积降到 96 次**，并预计算 304,128 个权重行和。四次独立运行各经过 8 步贪婪生成，每次 **10,036,224 个整数结果**和 **4,624 个边界张量**全部逐字节相同。

[编译器验证工具](docs/gather.zh-CN.md)重新读取实际发出的 StableHLO 并核验每个打包字节。
同一张图只在一次预填充调用中用错权重，两个编译器都把首词从 “The” 改成了 “France”。
若后端让原始 u8 和 i8 相乘并逐对饱和到有符号 16 位，可选的 Lean 检查会找出 **715 对**有风险的系数。激活先减 128 后，此风险对数降至 0。

[复现 Qwen 实验](docs/qwen-gather.zh-CN.md) · [无需模型的示例](docs/gather.zh-CN.md#无需下载模型) · [XLA HLO 与 IREE Flow](examples/gather/qwen/) · [实测报告](examples/gather/qwen/summary.json)

## 只差一个浮点刻度，会改变下一个词吗？

在 **Qwen2.5-0.5B-Instruct INT8** 上，增量 KV 缓存与整块重建各执行 8 步贪婪生成，
**3,888 次边界张量检查**均与原图逐字节相同。保持形状却接错共享头时，首个词元从 785 变成 99572。

另一条提示暴露了索引等价的数值边界。XLA 消去键广播后，首词从 “The” 变成 “To”。
我们又在完整 ONNX 原图上做了独立实验，只替换一个注意力分数，保留全部原算子。

| 第 2 层第 7 头的单个分数，编号从 0 起 | 输出投影量化比例 | 首词 |
| --- | --- | --- |
| 原值 `0x42298a62` | `0x3c7ad808` | The |
| **最接近精确点积的值** `0x42298a63` | **`0x3c7ad809`** | **I** |
| 分组算子的值 `0x42298a64` | `0x3c7ad808` | The |

Lean 从 64 对 binary32 输入证明中间值唯一最近。比例与词元变化来自 CPU 实测。
执行 `lake build` 并安装 [MLIR 依赖](requirements-mlir.txt) 后，用 `python tools/replay_gqa.py` 即可离线复核这个分数。

[运行 Qwen 与对照实验](docs/qwen.zh-CN.md) · [观测报告](examples/gqa/qwen.json) · [分数证明](examples/gqa/score.lean) · [优化后 CPU HLO](examples/gqa/cpu/prefill_grouped.hlo)

## 合并三个投影会改变意图分类吗？

我们替换了官方量化 **all-MiniLM-L6-v2** 编码器中的 18 个 Q/K/V 整数点积。
7 段 ONNX Runtime 子图与 6 次 JAX → StableHLO → XLA CPU 投影交替执行。
交换等宽的查询与键仍能通过类型检查，因此用作负对照。

| BANKING77 的 3,080 条测试问句 | 官方 ONNX | 三点积 XLA | 合并 XLA | 交换 Q、K |
| --- | ---: | ---: | ---: | ---: |
| 发生变化的整数投影值 | 0 | 0 | **0** | 1,290,088,168 |
| 发生变化的意图预测 | 0 | 0 | **0** | 2,628 |
| 用训练集固定类别中心分类的正确条数 | 2,606 | 2,606 | **2,606** | 437 |

两个正确版本的 **1,366,032,384 个整数结果**及最终隐藏状态逐字节匹配原图。
Lean 证明整数改写及其在给定前提下的组合性质，端到端数据来自实测。
固定权重时，XLA 每层只保留一次更宽的点积，消去了运行时拼接。

[复现实验](docs/minilm.zh-CN.md) · [完整报告](examples/minilm/banking77.json) · [等价证书](examples/minilm/fused.lean) · [反例证书](examples/minilm/swapped.lean)

[合并有符号字节 Q/K/V 投影](docs/qkv.md#中文说明) 能精确检查切片起点。交换等宽的查询和键时，Lean 给出的反例可以在 StableHLO 解释器和 XLA CPU 上复现。

## 验证 Q Kᵀ 的转置消除

![在 K［1,0］ 放置一个 1。错误的收缩轴会读取 K［0,1］，输出从 1 变成 0。](docs/attention-axis.svg)

安装 [Elan](https://github.com/leanprover/elan) 后运行以下命令。

```sh
lake build
.lake/build/bin/shlo-check --limit 0 examples/qkt.json
.lake/build/bin/shlo-check --emit-lean examples/qkt.json > /tmp/QKT.lean
lake env lean /tmp/QKT.lean
```

| [改写前](examples/mlir/qkt_before.mlir) | [改写后](examples/mlir/qkt_after.mlir) |
| --- | --- |
| 将 K 从 `[B,H,N,D]` 转置为 `[B,H,D,N]` | 直接使用 K |
| `dot_general` 收缩 Q 的轴 3 和转置后 K 的轴 2 | 收缩 Q 的轴 3 和 K 的轴 3 |

对每个输出位置 `[b,h,m,n]` 和每个深度 `d`，两条路径都读取 `Q[b,h,m,d]` 与 `K[b,h,n,d]`。示例的输出形状为 `[2,16,2048,4096]`，深度为 64，共 **17,179,869,184 对有序操作数**。检查器在扫描额度为零时返回 `same_inputs`，无需分配或执行完整张量。

[Lean 定理](StableHLO/DotImport.lean) 对两边使用的任意同一求值函数成立。浮点结果逐位一致还要求实际数值行为一致，包括累加顺序。后端可能选择不同的归约树。这个例子能验证消去一次 IR 转置，实际硬件加速和节省的内存需要另行测量。

## 复现不会触发形状错误的误优化

当键数量恰好等于深度时，[删除转置却忘记更新 RHS 收缩轴](examples/qkt-wrong.json)，模型仍可能通过类型检查。

```sh
.lake/build/bin/shlo-check examples/qkt-wrong.json   # 预期退出码 1
```

在右操作数的规范坐标 `[0,0,1,0]`，原程序读取 K 的 `[0,0,1,0]`，错误改写读取 `[0,0,0,1]`。证书证明操作数确实不同。针对这个具体反例，[复现脚本](tools/replay_qkt.py) 还构造了仅含一个非零元素的 Q 和 K，在 JAX CPU 与 StableHLO 参考解释器观察最终数值。

| 输出位置 `[0,0,0,1]` | 原程序 | 正确改写 | 错误改写 |
| --- | ---: | ---: | ---: |
| 小规模 f32 示例 | 1 | 1 | 0 |

脚本还逐个测试了 4 × 4 键矩阵的 16 个位置。每次只把 K 的一项和 Q 对应深度的一项设成 1。4 个对角位置都会漏掉错误，12 个非对角位置均能发现。脚本在 NumPy、JAX CPU 和参考解释器之间逐项核对完整输出。

## 直接检查 JAX 导出的 StableHLO

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-mlir.txt
python tools/check_mlir.py examples/mlir/qkt_before.mlir examples/mlir/qkt_after.mlir
python tools/replay_qkt.py
scripts/check.sh --all
```

[导入器](tools/check_mlir.py) 使用 MLIR 解析器、校验器和 SSA 依赖，支持一条独立布局链，或两条汇入同一末端 `dot_general` 的布局链。通过 `--dump-json` 可审阅送入 Lean 的属性，通过 `--emit-lean` 可导出对应的具体定理。解析、属性提取、编译器和设备运行时位于证明范围之外。

## 自动生成并验证改写

[优化原型](tools/fold_transpose.py) 通过 MLIR API 把点积前的转置吸收到批次轴和收缩轴属性里。只有候选通过检查，且 Lean 内核成功重放生成的定理后，工具才会输出改写后的 MLIR。

```sh
python tools/fold_transpose.py examples/mlir/qkt_before.mlir > /tmp/qkt_folded.mlir
python tools/fold_transpose.py --emit-lean examples/mlir/qkt_before.mlir > /tmp/QKT_fusion.lean
python tools/fold_transpose.py examples/mlir/swap_free_axes.mlir  # 预期退出码 1
```

最后一个候选能通过 MLIR 类型检查，但改写会对调两个等长的自由轴。Lean 发现操作数读取位置不同，工具拒绝输出错误的改写。详见[候选生成条件](docs/validator.md#generating-a-candidate)。

## 从一份 JAX 模块生成广播融合改写

[广播融合工具](tools/fuse_broadcast.py) 只需要原始 MLIR。工具构造候选、执行 MLIR 类型检查，从两份实际文本重新提取路径，并在 Lean 内核重放通过后才输出结果。使用上面的 Python 环境即可运行。

```sh
demo=$(mktemp -d)
python tools/fuse_broadcast.py examples/mlir/mask_before.mlir > "$demo/mask.mlir"
python tools/fuse_broadcast.py --emit-lean examples/mlir/mask_before.mlir > "$demo/Mask.lean"
lake env lean "$demo/Mask.lean"
python tools/fuse_broadcast.py examples/mlir/shared_key.mlir > "$demo/shared-key.mlir"
python tools/replay_mask.py
```

| JAX 原程序 | 融合后的一次广播 | 扫描预算为零时的符号验证 |
| --- | --- | --- |
| [注意力掩码](examples/mlir/mask_before.mlir) | 把 `[query,key]` 映射到 `[batch,query,head,key]` 的轴 `[1,3]` | 2,147,483,648 个输出位置 |
| [多个头共享 K](examples/mlir/shared_key.mlir) | 把 `[batch,key,depth]` 映射到 `[batch,head,depth,key]` 的轴 `[0,3,2]` | 点积的 17,179,869,184 对有序操作数 |

工具沿 SSA 依赖，合并含广播的连续轴变换。转置可以在广播前后，遇到 `reshape` 则分段处理。末端点积的左右输入路径都可以融合。[Lean 定理](StableHLO/Fusion.lean) 证明替换片段后，即使前后还有布局变换，结果仍然一致。单次证书检查从实际候选文本提取的路径。解析、属性提取与后端执行仍在证明范围之外。

[小规模复现脚本](tools/replay_mask.py) 把改写前后的 MLIR 直接交给 JAX CPU 编译器和 StableHLO 参考解释器运行。输入为含 15 个不同数值的 3 × 5 矩形掩码时，**1,920** 个输出均与 NumPy 一致。共享 K 的 **120** 个注意力分数也全部一致。[三循环反例](examples/mlir/broadcast_cycle.mlir) 展示了转置方向写反的后果。轴列表 `[2,0]` 和 `[1,2]` 都能通过类型检查，但只在输入 `[1,0]` 放一个 1 时，输出 `[0,0,1]` 在原程序与正确改写中为 1，在被拒绝的改写中为 0。

默认 `--limit 0`。重写成功的 JSON 报告写到标准错误并包含 `kernel_replay = true`。标准输出为 MLIR，加 `--emit-lean` 可改为输出证书。无可融合片段、非法轴、额外属性、结果不确定或证明重放失败时，工具不发布任何候选。完整约定见[使用文档](docs/validator.md#broadcast-fusion)。

## 把校准数据的列归约拆到各分片

[分片归约工具](tools/split_reduce.py) 把首轴上的 `concatenate → convert → reduce` 改写成局部归约与逐元素合并。四批形状为 `[4194304,128]` 的有符号字节共有 **2,147,483,648** 个元素。各批先按列求和，合并树只需接收 **512** 个 i32 部分和。这里统计的是 JAX 抽象图中的逻辑元素数，实际内存与通信开销取决于后端。

```sh
demo=$(mktemp -d)
src=examples/mlir/reduce_calibration.mlir
python tools/split_reduce.py "$src" > "$demo/parts.mlir"
python tools/split_reduce.py "$src" --candidate examples/mlir/reduce_local_calibration.mlir \
    --emit-lean > "$demo/Calibration.lean"
lake env lean "$demo/Calibration.lean"
python tools/replay_reduce.py --all
```

默认从原图生成改写。加 `--candidate` 可以核对另一份独立导出的 JAX 目标。工具从实际 MLIR 恢复归约体、初值和合并树，只有 [Lean 证书](examples/Calibration.lean) 通过内核重放后才输出。解析和后端执行属于外部验证环节。遇到不支持的类型、错误单位元、重复或乱序分片、可能溢出的行数时，退出码为 2，标准输出留空。

- 保持分片顺序时，结合律和双侧单位元足以保证任意合法归约树等价。额外重排分片时可再用交换律证明。支持空分片、i32 最大值与最小值、布尔 OR 和 AND。
- i8 先扩宽至 i32 再求和时，总行数至多 **2²⁴**。Lean 证明所有中间节点均可精确存储。再多一个 −128 就可能下溢。
- 浮点加法不满足结合律。输入四个 f32 值 `[33554432, 1, −33554432, 1]`，本次 JAX CPU 和参考解释器实测均从 **1 变成 0**。其他归约调度可能得到不同数值，工具拒绝这类改写。详见[证明与复现实验](docs/reductions.md)。

## 消除视觉模型中的三次转置

[示例卷积](examples/mlir/conv_stem.mlir)接收一张 224 × 224 的 RGB 图像。原图把输入从 NCHW 转成 NHWC，把滤波器从 OIHW 转成 HWIO，卷积后再把输出转回 NCHW。[工具](tools/fold_conv.py)将三次转置合入卷积的轴编号。[Lean 证书](StableHLO/ConvStem.lean)逐坐标证明 **118,013,952** 对有序操作数保持一致，包含补零位置。JAX CPU 执行改写前后两份实际 MLIR，在固定样本的 **802,816** 个输出位置上都与独立 int64 计算相符。

```sh
demo=$(mktemp -d)
src=examples/mlir/conv_stem.mlir
python tools/fold_conv.py "$src" > "$demo/folded.mlir"
python tools/fold_conv.py "$src" --candidate "$demo/folded.mlir" --emit-lean > "$demo/Stem.lean"
lake env lean "$demo/Stem.lean"
python tools/replay_conv.py
```

把输出中两个长度为 112 的轴交换，MLIR 仍能通过类型检查，Lean 会拒绝改写。固定合成图像和滤波器后，JAX CPU 测得 **790,906** 个位置的值改变，其中 `[0,0,0,1]` 从 30 变成 40。该数字只描述这一组测试输入。

若输入高、宽和通道数恰好都为 2，读错通道轴也能通过类型检查。[单点反例](StableHLO/ConvExample.lean)在 Lean、JAX CPU 和参考解释器上均得到原图和正确改写输出 1、错误改写输出 0。[24 组轴排列](tests/test_conv.py)均用 JAX CPU 对照独立整数计算。固定版本参考解释器执行一种非常规布局的原图时异常退出，因此这组测试中解释器只执行改写后的标准布局。详见[范围与复现说明](docs/convolution.md)。

## 其他案例

| 输入文件 | 可复现结果 |
| --- | --- |
| [attention.json](examples/attention.json) | 广播与转置合为一次广播，覆盖 2,147,483,648 个输出位置 |
| [cycle.json](examples/cycle.json) | 三阶置换 `[1,2,0]` 连用两次会改变 2 × 2 × 2 立方体的值。一般消去条件是两个置换互逆 |
| [mixed.json](examples/mixed.json) | 逐一核对转置加 reshape 的六个行主序位置 |
| [mixed.json](examples/mixed.json) 配合 `--limit 5` | 返回 `unknown`，只通过前缀检查不能接受改写 |

退出码 **0** 表示通过，**1** 表示发现差异，**2** 表示输入无效或不支持，**3** 表示预算不足。对于 `dot_general`，收缩前的有序操作数不同，最终数值仍有可能相同。

## 证明与测试

- `scripts/check.sh` 用 Lean 4.35.0 和 Python 标准库完成构建、定理依赖审计、`leanchecker` 重放、命令行测试和具体证书的内核验证，无第三方 Lean 包依赖。
- `python3 scripts/replay.py` 用独立内核 Nanoda 检查公开定理、传递依赖和四分片校准证书，并独立导出重放动态窗口三份证书、MiniLM 两份证书、GQA 七份证书、注意力图五份证书、Gather 七份证书和逐对饱和检测七份证书，含具体数值与部署反例。
- `scripts/check.sh --all` 增加 [192 对布局模块](tests/differential.py)的[参考解释器](https://openxla.org/stablehlo/reference)差分测试，含 50 个可用单点输入复现的反例，以及 [24 对多轴点积模块](tests/dot_differential.py)、[36 条五算子融合路径](tests/test_fuse.py) 和 [30 对归约图](tools/replay_reduce.py)，并在 JAX CPU 上编译执行小规模改写前后模块。还会运行 [QKV 合并测试](tests/test_qkv.py)、[GQA 检查](tests/test_gqa.py)、[整图校验测试](tests/test_attention.py)、[Gather 图与数据核验](tests/test_gather.py)及相应的解释器和 XLA 对照，另用 XLA 检查[全部 65,536 对有符号权重](tests/test_census.py)。
- 安装 [IREE 依赖](requirements-iree.txt)后，CI 在 XLA 和 IREE CPU 上编译三种格式的注意力图、Gather 示例与逐对饱和检测。
- 安装[模型依赖](requirements-minilm.txt)后运行 `python3 tests/test_minilm.py` 和 `python3 tests/test_qwen.py`，用本地两层网络检查分图、替换和核验流程，无需下载模型。`python3 tests/test_qwen_gather.py` 还会覆盖四组整数投影并重查剥离参数的真实模块。手动工作流的 `banking77` 和 `qwen` 选项可运行公开模型。

模型手工对应 [StableHLO 1.13.5 规范](https://github.com/openxla/stablehlo/blob/v1.13.5/docs/spec.md)。当前范围包括静态、非量化的 `reshape`、`transpose`、`broadcast_in_dim`，末端 `dot_general` 的有序操作数访问，首轴上的 `concatenate` 和部分精确 `reduce` 运算，使用单位步幅 `slice` 的整数投影合并、这些投影之前的末轴置换 `gather`、`dynamic_update_slice` 的缓存更新与后续 `dynamic_slice` 读取、分组注意力操作数，以及使用相同求值规则的稠密二维 `convolution`。投影使用普通整数张量，尚不支持 StableHLO 量化元素类型。这是独立项目，与 OpenXLA 无隶属关系。

## 引用

Ce Shen，[《A Complete Binary Test for Window Rewrites in lean-stablehlo》](https://hexagonmath.org/2612.12393v1)，Hexagon，2026 年。

[PDF](https://hexagonmath.org/pdf/2612.12393v1) · [下载 BibTeX](https://hexagonmath.org/api/bibtex/2612.12393v1)

```bibtex
@misc{hexagon:2612.12393v1,
  title={{A Complete Binary Test for Window Rewrites in lean-stablehlo}},
  author={{Ce Shen}},
  key={hexagon:2612.12393v1},
  howpublished={Hexagon preprint hexagon:2612.12393v1},
  year={2026},
  note={Contributor credit: Ce Shen. Text origin: Primarily AI-generated.
        All parts of this contribution have been checked and understood by a human.
        Declared AI tools: OpenAI generative AI tool (AI)},
  url={https://hexagonmath.org/2612.12393v1}
}
```
