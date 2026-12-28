# 在 MiniLM 的六层编码器中替换整数投影

[English](minilm.md) · [实测报告](../examples/minilm/banking77.json) · [Lean 语义](../StableHLO/QKV.lean) · [运行程序](../tools/replay_minilm.py)

同样是三个形状完全正确的输出，编译器如果接错了查询和键，用户的意图分类会受多大影响？
本例使用官方量化 MiniLM 编码器，在六层注意力中替换 18 个整数投影，让计算结果实际流入后续各层。
以 BANKING77 的 3,080 条测试问句比较三个编译版本与官方 ONNX 原图。

## 复现

用 Python 3.13 和仓库固定的 Lean 工具链运行。下面两条推理命令分别执行小型检索和完整实验，
每次需指定一个尚不存在的输出目录。

```sh
lake build
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements-minilm.txt
python tools/replay_minilm.py --download --cache minilm-cache --out minilm-run
python tools/replay_minilm.py --download --cache minilm-cache \
    --banking77 --freeze --benchmark 101 --out /tmp/minilm-bank
```

[下载器](../tools/minilm_inputs.py) 只补齐缺失的固定版本文件，每次读取都检查字节数和 SHA-256。
缓存齐备后可省略 `--download` 完全离线执行。
[小型检索](../examples/minilm/search.json) 含 6 条自写问句和 10 份文档。
[实测](../examples/minilm/report.json) 中错误图改变了 5 条问句的首位文档。这个小例子没有准确率标签。

## 从原图走到真实执行

```mermaid
flowchart LR
    A["ORT 当前层输入"] --> B["动态量化"]
    B -->|"u8 和零点"| C["XLA 投影与整数修正"]
    B -->|"激活尺度"| D["ORT 通道缩放和偏置"]
    C -->|"三组 i32 结果"| D
    D --> E["ORT 注意力、残差与前馈层"]
    E -->|"进入下一层"| A
    E -->|"完成第六层"| F["句向量"]
```

1. 用 ONNX Runtime CPU 执行未经改动的量化图，关闭图优化。给另一份图增加中间输出，
   要求最终隐藏状态与原图逐字节一致，从而取得各层投影和分段边界的参考值。
2. 将 975 个节点中的 957 个保留在 [7 段 ONNX 子图](../examples/minilm/partition.json) 中。
   其间 6 处各有 3 个 `MatMulInteger`，共享同一 `DynamicQuantizeLinear` 的 u8 激活和标量零点。
   [提取器](../tools/minilm_graph.py) 读取官方 `[输入,输出]` 的 i8 权重，并验证逐通道权重零点全为零。
   再用 NumPy int64 独立重算首批全部 7,077,888 个投影值，逐项复核 ONNX 结果。
3. JAX 将原始三点积程序降为 StableHLO。[改写器](../tools/fuse_qkv.py) 生成候选，
   重新解析前后两份 MLIR，核对切片与返回值，调用 Lean 内核重放证明。
   错误图交换的是修正之前的 Q、K 原始点积，通道修正、缩放、偏置仍在各自原位。
   改写器拒绝输出该图。测试程序单独构造它，先验证反例证书，再作为负对照执行。
4. XLA CPU 分别编译三份真实 MLIR。每个版本都交替执行 7 段 ORT 和 6 次 XLA。
   **进入下一层的是各版本自己产生的整数结果**。正确的两个版本必须逐批、逐字节通过
   45 个边界张量的对照，错误图中的偏差则会继续经过后续各层的动态量化。

| 工件 | 原始投影 | 合并投影 | 错误对照 |
| --- | --- | --- | --- |
| StableHLO | [三点积](../examples/minilm/original.mlir) | [一次点积后切片](../examples/minilm/fused.mlir) | [接错输出](../examples/minilm/swapped.mlir) |
| XLA CPU 优化后 | [三个 dot](../examples/minilm/original.hlo) | [一个 dot](../examples/minilm/fused.hlo) | 本地生成 |
| Lean | [通用上下文定理](../StableHLO/QKVContext.lean) | [等价证书](../examples/minilm/fused.lean) | [反例证书](../examples/minilm/swapped.lean) |

上表采用权重作参数的可复用程序。无需下载模型也能检查真实 MLIR 和重放证明。

```sh
python tools/fuse_qkv.py examples/minilm/original.mlir --function qkv \
    --candidate examples/minilm/fused.mlir --emit-lean
lake env lean examples/minilm/fused.lean
lake env lean examples/minilm/swapped.lean
python3 scripts/replay.py
```

增加 `--freeze` 会将六层真实权重分别作为常量编译，生成六个独立模块。
每个模块都要重新提取形状、核验并重放证明。它们共享同一组 Lean 数值参数。
**本地 `.weights.mlir` 包含权重**，仓库只保存不含权重的参数版示例与报告。
在本次 CPU 运行中，参数版合并后的 HLO 有一次权重拼接和三次权重行和归约，
而常量版六层都消去了这两类运行时操作。每层三个 `s32[1024,384]` 点积
合并成一个 `s32[1024,1152]` 点积，乘法总量相同。

## 实测结果与口径

| 对照项 | 官方 ONNX | 三点积 XLA | 合并 XLA | 交换 Q、K |
| --- | ---: | ---: | ---: | ---: |
| 1,366,032,384 个整数投影值中发生变化的数量 | 0 | 0 | **0** | 1,290,088,168 |
| 75,890,688 个最终浮点值中发生变化的数量 | 0 | 0 | **0** | 75,890,688 |
| 测试集内最近邻改变的条数 | 0 | 0 | **0** | 2,567 |
| 预测意图改变的条数 | 0 | 0 | **0** | 2,628 |
| 正确分类的条数 | 2,606 | 2,606 | **2,606** | 437 |
| 本实验准确率 | 84.61% | 84.61% | **84.61%** | 14.19% |

按 CSV 原顺序，用官方分词器将序列定为 64 个位置，每批 16 行。
最后一批重复末行补齐，再做动态量化。哈希和元素计数包含 8 行补齐的测试输入，
最近邻和分类统计均排除补齐行。

对有效位置做均值池化，再用 float64 归一化。最近邻在每个版本各自的测试向量中查找并排除自身。
意图分类则用**固定索引**。先用官方原图编码 10,003 条训练句，将每个类别的单位向量求和归一化，
再对测试句选取余弦相似度最高的类别中心。共 77 类，只有测试问句编码器发生变化。
这个实验用于度量改写对分类结果的影响，换用其他评估流程时结果可能不同。

[完整记录](../examples/minilm/banking77.json) 提供分层差异、版本和输入输出摘要。
按小端行主序，逐批串接最终隐藏状态，原图和两份正确编译图的 SHA-256 均为
`c6b805d3286e5b5428ca08df1c961c5c1a00018a09dac207a9a7d8e6c24b362e`。
首层常量版在一台 AMD EPYC 9654 主机上绑定 8 个逻辑 CPU，预热 5 次后交替同步执行各 101 次，
中位数从 2.542 ms 降至 2.466 ms，第 95 百分位从 2.909 ms 升至 3.191 ms。
输入已驻留在 CPU 设备，计时不含编译、传输和其余计算图，
无法据此推断端到端加速。

## 接入外部复核

```sh
python tools/replay_minilm.py --cache minilm-cache \
    --inputs ids.npz --sample sample.npz --out /tmp/minilm-cross-check
python tools/replay_minilm.py --cache minilm-cache \
    --full-inputs test.npz --out /tmp/minilm-stream
```

- 单批 `--inputs` 的 NPZ 包含 `input_ids`、`attention_mask`、`token_type_ids`，
  三者均为同形状的 int64 数组 `[B,S]`，其中 `1 ≤ S ≤ 256`。
  `--full-inputs` 自动按 16 行分批并重复末行补齐。改变分批方式可能改变动态量化结果。
- `--sample` 逐字节核验首批首层查询。NPZ 字段为 `a`、`a_zero`、`b`、`b_zero`、
  `expected` 和 `node`，权重按 ONNX 方向存放。可用 `--expected-hidden-sha256`
  核验完整输出摘要，或用 `--save-embeddings` 在本地保存去除补齐行的句向量。

## 证明范围与来源

[整数定理](qkv.md#中文说明) 覆盖点积、切片、合法的 i32 累加顺序和无符号激活修正。
[`CorrectAffine.in_context`](../StableHLO/QKVContext.lean) 允许同一确定性上下文多次使用该投影，
每次使用不同的权重及由前序计算决定的激活。前提是实际内核符合形式化的求和树和修正公式。
分图程序、JAX 包装、MLIR 提取、编译器、运行时、量化器及浮点行为由实验核对。
不同 CPU 的浮点实现或 [U8S8 中间饱和](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)
可能产生差异。正例中任一边界不一致即停止验证。

- [all-MiniLM-L6-v2 固定版本](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41)
  采用 Apache 2.0，使用 `tokenizer.json` 和 `onnx/model_qint8_avx512_vnni.onnx`。
- [PolyAI BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data)
  采用 [CC BY 4.0](https://github.com/PolyAI-LDN/task-specific-datasets/blob/57ec275d8078af65b7731c2a98be812d844a6d6b/LICENSE)。
  参见 Casanueva 等人的 [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807)。
  程序按原始顺序分词，只在仓库中发布汇总数据与哈希。
