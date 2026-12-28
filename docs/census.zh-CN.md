# 哪些整数投影可以安全地逐对饱和到 i16？

[English](census.md) · [改写工具](../tools/lower_pairs.py) · [证明](../StableHLO/GatherCensus.lean) · [Qwen 实测](../examples/census/qwen/summary.json)

若后端把无符号激活字节和有符号权重相乘，每两个相邻乘积相加后饱和到 i16，编译器还能把通道置换移入权重吗？有时一对系数就能决定结果。

在 Qwen2.5-0.5B-Instruct INT8 上，某次预填充投影的 **23,296 个整数只有一个改变**。XLA 和 IREE CPU 的首词都从 “The” 变为 “To”。保留安全的通道顺序后，所有结果逐位恢复。实验在 StableHLO 中显式写出逐对饱和。两种编译器执行普通宽点积时均与精确参考一致。

## 无需下载模型的反例

使用 Python 3.13 和新的输出目录。只跑 XLA 时可以仅安装 `requirements-mlir.txt` 并省略 `--backend both`。

```sh
lake build
python -m pip install --only-binary=:all: -r requirements-iree.txt
python tools/replay_census.py --backend both --out census-run
s=census-run/diagnostic/source.stablehlo
python tools/lower_pairs.py "$s" --weights census-run/weights.npz \
  --inputs census-run/inputs.npz --backend both --out census-repaired
python tools/lower_pairs.py "$s" --weights census-run/weights.npz \
  --candidate census-repaired --check
lake env lean census-repaired/certificate.lean
```

首个通道含 127 对和为 129 的正权重、128 对和为 −129 的负权重，末尾再补两个零。在全 255 输入上，这 **255 对**全部发生饱和，误差恰好相互抵消。零点为 255 时，两种编译器均得到下表的 i32 输出。

| 行 | U8 激活 | 输出 | 用于计数 |
| --- | --- | ---: | ---: |
| 0 | 全 0 | 32,895 | 锚点 |
| 1 | 全 255 | **0** | 锚点 |
| 2 | 第 0–507 个字节为 255 | 32,768 | 254 |
| 3 | 第 508–511 个字节为 255 | 127 | 1 |

编译后的解码器在三个通道分别恢复 **[255, 254, 0]**。自动改写保留 Gather，得到精确结果。如果强制消除 Gather，下面第一条命令以 **3** 退出并输出 Lean 反例，不发布有风险的程序。

```sh
python tools/lower_pairs.py "$s" --weights census-run/weights.npz \
  --policy packed --emit-lean > refused.lean
lake env lean refused.lean
```

## 接入自己的独立投影图

[源图约定](gather.zh-CN.md)要求一个或多个仿射 U8 × S8 投影共享末轴 Gather，源图用居中后的有符号字节做宽点积。输入是静态 U8 [B,M,K] 激活、U8 标量零点与 NPZ 中的对称 S8 [N,K] 权重，按 `w0`、`w1` 等命名。这里 K 必须是正偶数且不超过 65,534。工具接受文本、MLIR 字节码与 JAX 可移植文件。改写后的图读取一张 [所有 N 之和,K] 权重表和一份 i32 权重行和，按原顺序返回各输出端口。

* `--policy packed` 把置换移入权重，消去 Gather。`--policy ordered` 合并多张矩阵，同时保留原权重顺序与一次激活 Gather。
* 默认的 `auto` 检查两种物理排列，优先选择安全的 packed。若两者都不安全，改用[精确有符号点积](gather.zh-CN.md)。自动策略只在已有的安全排列中选择。
* `--out` 把 `lowered.<后缀>`、含 `bank` 和 `sums` 的 `parameters.npz`、`plan.json`、`certificate.lean` 和摘要报告写到新目录。`--candidate` 重新核验程序及实际 NPZ 字节。传入 `--inputs` 时，两图都须与独立 i64 计算一致。退出码 2 表示格式或适用范围不符，3 表示存在不安全配对，4 表示实测输出有差异并阻止发布。
* 对自己的图运行 `python tools/replay_census.py --source SOURCE --weights WEIGHTS --backend both --out diagnostic`。它按真实置换、通道数和权重生成新的探针图。诊断会有意执行被拒绝的模板，发布时请使用 `lower_pairs.py`。只编译可信文件。

## 为什么有限探针足以刻画所有输入

对物理上相邻的一对，令 `pᵢ = x[2i]w[2i] + x[2i+1]w[2i+1]`。目标计算 `sum(clamp(pᵢ, −32768, 32767)) − z·sum(w)`。先用两个步长为 2 的 [StableHLO slice](https://openxla.org/stablehlo/spec#slice) 分离奇偶通道，再做 i32 乘加、[截断到取值范围](https://openxla.org/stablehlo/spec#clamp)、转成 i16 并转回 i32，最后从零开始做 i32 归约。当且仅当 `abs(w[2i]+w[2i+1]) ≤ 128` 时，这一对对任意 U8 激活均无饱和。

取零点 z = 255。每个窗口把连续 508 个字节置为 255，末窗可更短，其余字节为 0。未饱和的贡献和零点修正项模 255 都为零。两个饱和端点的余数均为 127，且 `−2 × 127 ≡ 1 mod 255`。每窗至多 254 对，余数能唯一确定数量。解码器只读取 i32 输出矩阵。按 StableHLO 的有符号 [remainder](https://openxla.org/stablehlo/spec#remainder) 语义，先计算 `rem(510 − 2·rem(y,255),255)` 再对窗口行求和。即使 y 等于 INT32_MIN 也安全。前两行固定 [ONNX 动态量化器](https://onnx.ai/onnx/operators/onnx__DynamicQuantizeLinear.html) 的端点，f32 输入只含 −255 和 0，实测尺度为 1。

[逐对运算语义](../StableHLO/GatherNarrow.lean)证明了 i32 乘加、归约及修正的精确性，允许已经发生饱和的字值按任意排列和二叉树归约。[Request.Lowered](../examples/census/ordered.lean) 在字节映射与选定权重表扫描通过的条件下，保证每个通道等于源图的仿射结果。[Census.complete](../StableHLO/GatherCensus.lean)证明，在这个逐对计算模型中，所有窗口与宽点积一致等价于对**所有 U8 激活和零点**都一致。[Request.Counted](../examples/census/decoder.lean)把输出计数、原生扫描和逐通道精确性联系起来。观测前提要求指定的物理分窗、饱和方式与归约输入。定理无法凭空识别未知硬件的内部算法。

## 复现完整 Qwen 实验

```sh
python -m pip install --only-binary=:all: -r requirements-minilm.txt -r requirements-iree.txt
python tools/replay_qwen_census.py --download --backend both --save-sites \
  --prove-bytes --out qwen-census
a=qwen-census/layer7
python tools/lower_pairs.py "$a/source.stablehlo" --weights "$a/weights.npz" \
  --inputs "$a/inputs.npz" --backend both --out layer7-repaired
lake env lean qwen-census/Operands.lean
```

[模型版本、摘要与置换图](qwen-gather.zh-CN.md)均固定。已有缓存时省略 `--download`。`--census-only` 跳过生成。`--save-sites` 与 `--prove-bytes` 会在本地保留真实操作数。后者让 Lean 内核从 896 个激活字节和 896 个权重字节重新计算这个反例。默认也会重新生成并重放[448 个配对和](../examples/census/Intervention.lean)。

### 全部 168 个投影

[模型适配器](../tools/qwen_census.py)逐一对照公开模型中的原始权重。K = 896 时用 4 行输入，K = 4,864 时用 12 行。对保留置换的图，先对探针做逆置换，保证每个物理窗口完整。比较修复结果时另跑一次与 packed 路径完全相同的逻辑输入。

| 编译路径 | 解出的危险对数 | 相同输入下不同的 i32 输出数 |
| --- | ---: | ---: |
| 原始置换图，有符号宽点积 | 0 | 0 |
| 打包宽点积 | 0 | 0 |
| 打包后对原始 U8 × S8 逐对饱和 | **715** | **1,130** |
| 保留置换并逐对饱和 | 0 | 0 |
| 自动选择，76 组保留、20 组消除 Gather | 0 | 0 |

每个编译器的每条输出流包含 1,388,544 个 i32。178,913,280 个物理配对中有 715 对可能发生饱和，涉及 304,128 列中的 539 列和 168 个投影中的 123 个投影，单列最多 19 对。权重静态检查给出位置，编译后的解码器独立给出数量。自动路径使用选中模板的输出。

如有 [lean-quantization 的实测目录](https://github.com/shencebebetterme/lean-quantization/tree/12a95a7462afb9bb1d089b37d02c654d6f86e2df/examples/census)，可给模型命令加 `--reference /path/to/qwen.stock`，核对按原始节点顺序拼接的小端整数流和每个事件位置。[记录的实验](../examples/census/qwen/summary.json)中，宽点积和修复输出与两份宿主机 ORT 文件一致。显式饱和与两份 Haswell ORT 文件、AVX2 对照和 oneDNN 一致。两个编译器均逐字节复现 `observed.bin`。不使用这个选项时，无需访问其他仓库。

### 单个标量改变首词

用固定 ChatML 模板输入 “How do you pronounce this word?”，从空缓存开始。只有第 7 层 `o_proj` 使用被拒绝的打包饱和内核，其他投影使用宽点积。[全输入检查](../examples/census/qwen/refused.lean)在该矩阵的 401,408 对系数中只找出一个危险对。真实激活也触发了它。

| 实测量 | 值 |
| --- | --- |
| 词元行、输出通道、K 坐标，均从零开始 | 0、490、290–291 |
| 激活、权重 | [155, 216]、[−44, −127] |
| 原始配对和 → i16 → i32 | −34,252 → −32,768 |
| 零点 × 权重行和 | 156 × 121 |
| 修正后的输出 | −15,152 → −13,668 |

该次隔离实验把 “The” (785) 改成 “To” (1249)。另外，在完整的有序 ONNX 图中只加[一次 ScatterND](../tools/pair_intervention.py)，覆盖该投影中的一个 i32 标量。分别写入原值和变化值，逐位复现相应的 logits 与全部 48 个 K/V 缓存张量。所有投影都采用被拒绝的打包路径时，首词变为 “1” (16)。安全策略恢复了 “The”。

在 “What is the capital of France?” 上，宽点积和自动修复均生成 “The capital of France is Paris.”。错误路径从第 6 个词元开始分岔，8 步后为 “The capital of France is the capital of”。每条路径都使用自己的贪婪输出与缓存。

可直接阅读[打包图](../examples/census/qwen/packed.mlir)、[保留置换的图](../examples/census/qwen/ordered.mlir)、[XLA HLO](../examples/census/qwen/xla_packed.hlo)、[IREE Flow](../examples/census/qwen/iree_packed.flow.mlir)。[解码器](../examples/census/qwen/decoder.mlir)也有独立的 [XLA](../examples/census/qwen/xla_decoder.hlo) 与 [IREE](../examples/census/qwen/iree_decoder.flow.mlir) 产物。XLA HLO 中有显式 clamp，Flow 中保留了有符号 max/min。由此不能推断最终选择了某条具体 CPU 指令。

[SSA 检查器](../tools/narrow_ir.py)、NPZ 与 ONNX 适配、原生执行、编译器实现、模型输出及速度均在证明范围之外。显式逐元素乘法可能开销很大，本实验不作加速承诺。
