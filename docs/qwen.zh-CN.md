# 在 CPU 上复核 Qwen2.5

[English](qwen.md) · [实测报告](../examples/gqa/qwen.json) · [运行脚本](../tools/replay_qwen.py)

推理编译器面临两个独立问题。追加 KV 缓存时，能否沿用旧的共享头展开结果？
改写点积的批处理维度后，能否完全消去这次展开？
前者在状态满足不变量时保留有效前缀。后者保留每个收缩位置的有序操作数，数值等价还需要相同的求值规则。
贪婪生成能同时检验这两种保证的实际意义。

也可[将两次点积和 softmax 一起导出](attention.zh-CN.md)，验证可移植的 StableHLO 文件，
交由 XLA 和 IREE 编译运行。编译边界不同，实际生成的词元也可能不同。

## 无需权重的最小复现

在仓库根目录运行。使用 Elan 提供的 Lean 4.35.0 和 Python 3.13。

```sh
lake build
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-mlir.txt
python tools/replay_gqa.py
lake env lean examples/gqa/score.lean
python scripts/replay.py
```

[分数证书](../examples/gqa/score.lean) 只包含一个实测点积的 64 对中间值。
[离线脚本](../tools/replay_gqa.py) 从这些值重新生成完整证明，保留预填充阶段的张量形状，
只把对应的一行和一列设为非零，再执行改写前后两张图。安装依赖后无需下载模型或联网。

| AMD EPYC 9654 上的结果 | [展开 K](../examples/gqa/prefill_original.mlir) | [分组点积](../examples/gqa/prefill_grouped.mlir) |
| --- | --- | --- |
| StableHLO 解释器 | `0x42298a62` | `0x42298a62` |
| XLA CPU | `0x42298a62` | `0x42298a64` |
| 精确和唯一最近的 binary32 值 | `0x42298a63` | `0x42298a63` |

在优化后的 HLO 中，点积结果形状从 [14 × 26 × 26](../examples/gqa/cpu/prefill_original.hlo)
变成 [2 × 182 × 26](../examples/gqa/cpu/prefill_grouped.hlo)，同时消去广播。实验没有测量具体机器指令顺序。
其他 CPU 或后端可以产生不同结果。

## 运行 24 层模型

```sh
python -m pip install --only-binary=:all: -r requirements-minilm.txt
python tests/test_qwen.py
python tools/replay_qwen.py --download --cache qwen-cache --out qwen-run
```

每次运行请指定新输出目录。共享模型依赖包含 ONNX、ONNX Runtime 和 Tokenizers。
首次下载约 519 MB。这个短例子建议至少预留 7 GiB 可用内存。省略 `--download` 时，四个文件都必须已存在。
程序每次都会[核对长度和 SHA-256](../tools/qwen_inputs.py)。
输出含精简的 `summary.json`、逐步摘要和逐点积误差 `report.json`，
以及各静态形状对应的 MLIR、优化后 CPU HLO 和 Lean 证明。
加上 `--save-witness` 后，如果两条 XLA 路径在首词上出现分歧，还会在本地保存定位到的点积输入。

- `--cache-only` 仅检查主请求的缓存路径。
- `--question` 替换主请求的用户问题。加 `--no-diagnostic` 可跳过第二条固定提示。
- 默认 `--capacity 64 --max-new-tokens 8`。容量须至少容纳提示与除最后一个之外的待生成词元。
  工具会保留参考执行记录，并按形状编译点积，适合短序列实验。

使用[固定版本的社区导出](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/tree/22942cb7d7ba4cc81bb4673549ca4d4614469b5e)中的
`onnx/model_int8.onnx`。[上游模型卡](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) 标注 Apache-2.0。
仓库不分发权重。程序核对[模型配置](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/blob/22942cb7d7ba4cc81bb4673549ca4d4614469b5e/config.json)，
仅适配这份导出。投影使用动态量化，注意力与 KV 缓存采用 f32。

## 生成路径与对照

下列模板最后一行末尾也有一个换行。分词时不补特殊词元。
每条路径都从 48 个空缓冲区开始，批量为 1，注意力掩码全为 1，位置连续，
直接选取最大 logit，无惩罚和采样。停止词元为 151645 和 151643。

```text
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
What is the capital of France?<|im_end|>
<|im_start|>assistant
```

| 实验 | 法国首都问题，26 词元预填充后解码 7 次 | “How do you pronounce this word?”，仅预填充 |
| --- | --- | --- |
| ONNX Runtime CPU 原图 | The capital of France is Paris. | The |
| XLA 整块重建与增量缓存 | 每个受检边界的字节都相同 | The |
| 错误平铺 KV 头 | 首词元 99572 | 首词元 101325 |
| 48 个 XLA 点积先展开右侧操作数 | 生成序列相同 | The |
| XLA 分组点积 | 生成序列相同 | To |
| 点积分组顺序错误 | 首词元 14374 | 首词元 220 |

各路径独立使用自己生成的词元和缓存。主请求参考序列为
`[785,6722,315,9625,374,12095,13,151645]`，含最后的停止标记。
第二个例子从 9 个长度均为 26 的提示中筛选出来，只用于定位数值敏感性，不能据此估算发生率。
“The” 与 “To” 的 logit 差从 +0.21159 变为 −0.09873。
实测使用 ONNX Runtime 1.24.4 CPU，关闭图优化，JAX 和 jaxlib 均为 0.8.2。

[ONNX 适配器](../tools/qwen_graph.py) 先把带观测点的整图与原图逐字节核对，覆盖所有 logits 和 48 个返回缓冲区。
再按数据依赖划分子图，逐段通过 ONNX 检查器。[CPU 执行器](../tools/qwen_kernels.py)
把 XLA 的实际输出送入下一段 ONNX 子图。

### 增量缓存

按照 [GQA 头部复制规则](https://github.com/huggingface/transformers/blob/v4.43.4/src/transformers/models/qwen2/modeling_qwen2.py#L149)，
查询头 `q` 读取 `q // 7` 对应的共享头。交换广播轴的次序会读取 `q % 2`，
使 14 个查询头中的 1、3、5、8、10、12 号头接错。输入输出类型完全相同。
Lean 提供可执行的[单点反例](../examples/gqa/cache_tiled.lean)。

25 段 ORT 子图与 24 次 XLA 调用交替执行，每层一次。K、V 各占一个独立通道。
先更新紧凑的 `[2,2,C,64]` 缓冲区。[原程序](../examples/gqa/cache_original.mlir) 将更新后的整个缓冲区展开为
`[2,14,C,64]`。[候选程序](../examples/gqa/cache_incremental.mlir) 仅展开新增块，
在同一游标处更新已有视图。执行器截取有效前缀，再继续计算注意力。

[轨迹定理](../StableHLO/KVCache.lean) 要求两份有效前缀表示同一历史，游标等于历史长度，且每次追加都能放入剩余空间。
越界时 [StableHLO dynamic_update_slice](https://github.com/openxla/stablehlo/blob/v1.13.5/docs/spec.md#dynamic_update_slice)
会截断起始位置，可能覆盖已有记录。程序检查容量及两份前缀。未使用的尾部允许不同。
视图过期或后续算子读取尾部时，不能应用该变换。
[CacheRequest](../StableHLO/GQACache.lean) 把定理实例化到给定形状和头映射。

主请求检查了 243 个边界张量 × 8 步 × 2 条正确路径，共 3,888 次，含所有 logits、紧凑缓存和展开后的头。
容量为 64 时，解码的 HLO 广播从 [64 个位置](../examples/gqa/cpu/cache_original.hlo)
减为 [1 个位置](../examples/gqa/cpu/cache_incremental.hlo)。原 ONNX 动态图每步需要展开 27 至 33 个有效位置。
紧凑缓存本身为 1.5 MiB，保留扩展视图额外需要 10.5 MiB。
实际耗时还受缓冲区复制、主机传输与校验影响。这里没有测量吞吐提升。

### 紧凑点积

对 QKᵀ 和概率乘 V，[改写](../StableHLO/GQADot.lean) 将
`[B,H,M,D]` 重排为 `[B,K,G,M,D]`，其中 `H=K*G`。
仅对 `[B,K]` 批处理，保留 G 为自由轴，沿 D 与紧凑右操作数 `[B,K,D,N]` 收缩，
最后还原为 `[B,H,M,N]`。Lean 证明每个收缩位置的有序操作数相同。
数值等价还需要共用相同的求值函数。参见 [StableHLO 点积规范](https://github.com/openxla/stablehlo/blob/v1.13.5/docs/spec.md#dot_general)。

此路径保留原始 ONNX 缓存拼接。键转置、标量乘法和时间长度读取直接使用紧凑键，
在 49 段 ORT 子图之间替换每层的两个点积。
另有一次隔离测量，核对与原图相同的缩放后输入，并排运行两种 XLA 点积，再把原图结果送回下游。
此时所有 logits 和缓存都必须与原图一致。相同输入下，主请求 384 个点积调用中有 32 个出现位差异，
诊断请求 48 个调用中有 24 个出现位差异。

## 单个标量的两个独立实验

[二分定位定理](../StableHLO/Intervention.lean) 适用于任意确定性有限流水线。
如果两套完整执行方案给出不同标签，先逐个交换算子，再逐个交换选定算子的扁平化输出，
可以找到两个相邻的混合执行。它们对该算子的输入完全相同，仅改变一个输出标量就导致标签不同。
即使中途标签又变回去，定理依然成立。定位结果不保证是最早出现差异的位置。

在诊断请求中，[脚本](../tools/qwen_intervention.py) 运行 24 次混合方案。
前四个点积采用分组方案，第 2 层的前 5,163 个注意力分数也采用分组方案，其余点积先展开再计算。
把下一个分数 `[批次=0,头=7,查询=16,键=15]` 切换到分组结果，首词从 “The” 变为 “I”。
编号均从 0 起。两条混合路径与整图统一使用分组或展开的实验分开记录。

随后在固定位置进行了[两次整图对照](../tools/qwen_rounding.py)。

1. 在原图 QKᵀ 后插入一次 [ScatterND](https://onnx.ai/onnx/operators/onnx__ScatterND.html)，
   核对替换前后整个分数张量。写回原值时所有模型输出必须一致。
   将 `0x42298a62` 改为最接近精确点积的 `0x42298a63`，有 17 个 softmax 输出和 52 个 PV 元素发生变化。
   23,296 个量化激活整数和零点 73 均保持不变。输出投影的激活量化比例从
   `0x3c7ad808` 升至 `0x3c7ad809`，首词变为 “I”。
   改为 `0x42298a64` 时，量化比例和首词都回到原来的值。
2. 另取原图副本，所有分数保留原值，单独提供上一步观测到的激活量化比例。
   对每个测试值，所有 logits 和所有返回的 KV 字节均与对应的单分数干预一致。

[binary32 证明](../StableHLO/Binary32.lean) 将有限的
[IEEE 单精度数值](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_math.html)
表示成 2⁻¹⁴⁹ 的整数倍，点积则用 2⁻²⁹⁸ 为单位，证明精确值为
`381771419335326403 / 9007199254740992`。
由相邻中点之间的严格不等式和单调性，候选值比其他**一切有限编码**都更接近精确值。
检查器覆盖有两侧有限邻居的正数，排除中点平局。编译器可能在累加期间进行多次舍入。
实验不要求后端只能在整个点积结束时舍入一次。

## 检查自己的 MLIR

```sh
python tools/fold_gqa.py examples/gqa/cache_original.mlir --allow-live-prefix --cursor 26 > /tmp/cache.mlir
python tools/fold_gqa.py examples/gqa/prefill_original.mlir --allow-same-inputs > /tmp/grouped.mlir
python tools/fold_gqa.py examples/gqa/prefill_original.mlir --emit-lean > /tmp/Grouped.lean
lake env lean /tmp/Grouped.lean
python tools/fold_gqa.py examples/gqa/cache_original.mlir --candidate examples/gqa/cache_tiled.mlir
```

最后一条命令返回 1。[工具](../tools/fold_gqa.py) 核验实际序列化后的两份 MLIR，
重新提取请求，并在输出任何候选图之前重放 Lean 定理。
只支持[单个 @main 函数](../tools/gqa_mlir.py)且各维为静态正数。
缓存游标为标量 i32，点积精度要求两项 DEFAULT。拒绝额外算子、编码及未知属性。
`--cursor` 只能核对一次指定位置。调用方每次执行都必须维护前缀不变量。

退出码 0 表示成功，1 表示已证明反例，2 表示不支持或重放失败，3 表示尚未指定接受相应前提的选项。
`--emit-lean` 单独输出证明，含错误候选的反例证书。负例只在专门的本地测试中执行。

Lean 验证索引语义、缓存轨迹、定位定理和给定输入的精确点积。
解析器、ONNX 适配层、实际激活、编译器、CPU、分词和生成仍依赖软件实现或实测。
CI 以[本地模型](../tests/test_qwen.py)离线检查。手动工作流的 `qwen` 选项可运行固定版本的完整实验。
