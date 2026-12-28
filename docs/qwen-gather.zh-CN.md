# 用两个 CPU 编译器回填 Qwen2.5 的全部整数投影

[English](qwen-gather.md) · [CLI 与证明边界](gather.zh-CN.md) · [实测记录](../examples/gather/qwen/summary.json) · [编译器产物](../examples/gather/qwen/)

**Qwen2.5-0.5B-Instruct INT8** 的一个部署版本在 96 处显式重排激活，目的是避免相邻乘积之和饱和。换到支持精确有符号点积的后端后，我们把重排移入离线权重打包，合并共享激活的投影。程序与参数接口同时改变。XLA 和 IREE 两个 CPU 编译器分别执行原图与改写图，覆盖全部 24 层及每一步解码。

## 运行模型

使用 Python 3.13 和全新的输出目录。首次下载约 520 MB。省略 `--download` 可强制只使用本地缓存。

```sh
lake build
python -m pip install --only-binary=:all: -r requirements-minilm.txt -r requirements-iree.txt
python tools/replay_qwen_gather.py --download --backend both --save-sites --out qwen-gather
```

[固定版本的公开模型](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/tree/22942cb7d7ba4cc81bb4673549ca4d4614469b5e)使用与[缓存实验](qwen.zh-CN.md)相同的提示词模板、空缓存和贪婪解码器。[适配器](../tools/qwen_ordered.py)从公开模型和[两组交换序列](../examples/gather/orders.json)重建 [qorder 修复图](https://github.com/shencebebetterme/lean-quantization/tree/de91896872c5d38e87202fe21a386485e89b25cf/examples/qwen)，复现无需另一个仓库。已有部署产物时可以传入 `--ordered /path/to/perm.onnx`。两条路径必须得到相同的序列化 ONNX 文件摘要。

```text
原模型    41834041ab1b29eff9fc592f1a29a1844133aea35832ea9fa91682be13016100
修复图    f61d60c24759a3e10e814e873fc44601f9364bf41fc06cec486ac2285a127ef6
```

`--question` 可替换固定 ChatML 模板中的用户消息。为保存各内部张量，本地实验限制含模板的输入最多 128 个词元。`--max-new-tokens` 范围为 1–32，默认 8。输出中的 `report.json` 含词元 ID、权重摘要、逐步结果摘要和逐对检查记录。`--save-sites` 会额外保留第 0 层 QKV、门控与上投影，以及第 3 层注意力输出投影的权重与真实激活。有敏感输入时请将这些文件留在本地。

## 改写范围

| 每层重复一次 | K | 各输出宽度 | 点积数变化 |
| --- | ---: | --- | ---: |
| 查询、键、值 | 896 | 896、128、128 | 3 → 1 |
| 注意力输出 | 896 | 896 | 1 → 1 |
| 前馈门控与上投影 | 896 | 4,864、4,864 | 2 → 1 |
| 前馈下投影 | 4,864 | 896 | 1 → 1 |

1. 匹配只服务于这些 `MatMulInteger` 的末轴 Gather，核对同一份 `DynamicQuantizeLinear` 激活、标量零点和索引表，以及不可变、有符号、零点为 0 的权重。其余 3,096 个 ONNX 节点仍由 97 段 ONNX Runtime CPU 执行。
2. 按匹配到的算术构造独立的 JAX 可移植 StableHLO。验证器重新读取两份实际产物，逐条核对 SSA 数据流并重放[具体形状的 Lean 证明](../examples/gather/qwen/gate_up.lean)。两种词元长度和四组投影形成八份模板。
3. 在每种长度下，编译后的 Lean 判定器逐项检查 357,826,560 个不同位置的权重字节和 304,128 个行和。按端口拆开权重并恢复 ONNX 布局后，**168 个矩阵的 SHA-256 全部与原版公开模型相同**。
4. 用 XLA 与 IREE LLVM CPU 编译原图和改写图，共得到 32 个执行产物。每条路径独立将结果回填到 ORT，并消费自己生成的词元和 KV 缓存。ORT 关闭图优化。逐一比较分段边界与修复图中暴露的内部张量，另行核对增加输出端口没有改变模型结果。

导出的模块从 **168 次点积降到 96 次**。168 次权重归约改为预计算。96 个激活 Gather 的逻辑结果总计在 26 词元预填充时占 4,712,448 字节，单词元解码时占 181,248 字节。这里统计张量尺寸，峰值内存、实际读写流量与耗时取决于编译器和执行策略。

以预填充的门控与上投影为例，可对照从可移植产物解码的[原始](../examples/gather/qwen/source.mlir)与[优化](../examples/gather/qwen/optimized.mlir)模块。本次 EPYC 9654 上，[原图的 XLA HLO](../examples/gather/qwen/xla_source.hlo) 有一次 Gather、两次归约和两次点积，[优化后](../examples/gather/qwen/xla_packed.hlo)剩一次点积和两次切片。IREE Flow 的调度从[六次](../examples/gather/qwen/iree_source.flow.mlir)降到[四次](../examples/gather/qwen/iree_packed.flow.mlir)，其中包含**两次 `slow_memcpy`**。这些是结构变化。脚本会在本地保存主机 CPU 对应的 VMFB 二进制。仓库保留了文本产物，省略源位置或缩短本地文件路径，并清理行尾空白。VMFB 哈希只标识一次构建，主机指令集、文件名与源码位置都可能改变它。

## 真实生成与两种失效

> What is the capital of France?

| 每个编译器各自跑一遍 | 预填充 logits 发生位变化的数量 | 首个词元 | 贪婪生成结果 |
| --- | ---: | ---: | --- |
| 修复图投影 | 0 | 785 | The capital of France is Paris. |
| 打包后投影 | 0 | 785 | The capital of France is Paris. |
| 仅第 0 层 QKV 用错一次权重 | 3,950,335 / 3,950,336 | 785 | The capital of France is Paris. |
| 仅第 3 层注意力输出投影用错一次权重 | 3,950,336 / 3,950,336 | 49000 | France's capital is Paris. |

四次正确执行各有 **10,036,224 个整数投影结果**和 **4,624 个边界张量**逐字节相同，其中包括 8 步的 logits 和每步 48 个 KV 缓存张量。在这台 CPU 上，公开原模型与修复图在 ORT 上的词元与逐步摘要也完全相同。

两个错误候选保留了参数类型、形状和全部行和。实验刻意绕过拒绝，仅在一次预填充调用中沿用旧权重，后续解码全部使用正确权重。第二例的首步 logit 差值 `The − France` 从 +5.842424 变成 −0.239239。[独立 Lean 见证](../examples/gather/qwen/stale_output3.lean)给出第 115 个下标的脉冲输入，两边预测结果为 1 与 4。两个编译器都复现了它。如果只比较生成文本，就会漏掉第一例。

## 后端能否使用逐对饱和？

[逐对检查](../StableHLO/GatherPair.lean)对每种解释都覆盖 178,913,280 对系数。以下下标从 0 开始。

| 权重顺序与激活字节 | 存在风险的系数对 | 涉及行数 | 涉及分组 |
| --- | ---: | ---: | ---: |
| 修复图顺序，原始 u8 | 0 | 0 | 0 |
| 打包后顺序，原始 u8 | **715** | 539 | 76 |
| 打包后顺序，激活减 128 | 0 | 0 | 0 |

第 3 层下投影、提示第 25 行、输出通道 62，K 下标 2,246、2,247 的两个激活都等于零点 253。打包后对应权重为 −7 和 −127。未修正的原始字节乘积之和是 −33,902，在减去零点前做有符号 16 位饱和将其截到 −32,768，模拟输出从 **6 变为 1140**。XLA 和 IREE 实测的有符号点积路径均为 6。参看[内核可重放的四项反例](../examples/gather/Saturation.lean)与独立的 [oneDNN 实机记录](https://github.com/shencebebetterme/lean-quantization/blob/de91896872c5d38e87202fe21a386485e89b25cf/examples/onednn/Qwen.zh-CN.md)。需要保留原始 u8 配对安全性时，另一个[上游折叠方案](https://github.com/shencebebetterme/lean-quantization/blob/de91896872c5d38e87202fe21a386485e89b25cf/examples/onednn/Deployment.zh-CN.md)跨过 SwiGLU 移动 24 处置换。这里的改写只在整数投影内部进行。

可用独立 CLI 重查真实门控与上投影。两条命令分别要求减 128 后的字节与原始 u8 满足逐对饱和保护。

```sh
site=qwen-gather/gate_up_1x26
python tools/fuse_gather.py "$site/source.stablehlo" --weights "$site/weights.npz" \
  --candidate "$site" --pair-guard centered --inputs "$site/inputs.npz" --backend both --check
status=0
python tools/fuse_gather.py "$site/source.stablehlo" --weights "$site/weights.npz" \
  --candidate "$site" --pair-guard raw --emit-lean > qwen-gather/unsafe.lean || status=$?
test "$status" = 3
lake env lean qwen-gather/unsafe.lean
```

第 0 层这组投影共有 4,358,144 对，仅一对在原始 u8 下有风险。第 1,486 行的 K 下标 646 起，权重为 −127 和 −7。两个 255 的乘积和为 −34,170。[拒绝证书](../examples/gather/qwen/raw_pair.lean)重放这个局部反例。逐对检查不判断编译器实际选择了哪条指令。

Lean 证明覆盖提取后的整数行、置换、修正与所选的逐对检查。ONNX 匹配、JAX 片段生成、序列化、原生判定、CPU 编译、分段调度和自回归结果都在内核证明范围外。结论不延伸到任意 ONNX 图或浮点改写。
