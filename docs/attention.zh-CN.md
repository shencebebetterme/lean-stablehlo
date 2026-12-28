# 在 JAX 导出的完整注意力图中验证改写

[English](attention.md) · [命令行](../tools/rewrite_attention.py) · [源图](../examples/attention/source.mlir) · [Qwen 实测](../examples/attention/qwen.json)

默认改写把键的转置提前到复制共享头之前。示例中有两个键头，每个对应七个查询头，提示长度为 26。
转置的操作数从 **23,296** 个元素缩到 **3,328** 个。[Lean 证明](../StableHLO/GQAInline.lean)
对任意正维度给出这个比例，并证明下游读取的张量值不变。这里统计的是中间表示中的元素个数，实际耗时、
访存和内存分配还取决于后端编译结果。

## 无需权重的复现

在仓库根目录使用 Elan 和 Python 3.13。请用新的输出目录，只编译来源可信的模块。

```sh
lake build
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements-iree.txt
python tools/replay_attention.py --backend both --out attention-run
python tools/rewrite_attention.py attention-run/portable/source.stablehlo \
  --inputs attention-run/inputs.npz --backend both --out attention-optimized
lake env lean attention-optimized/certificate.lean
```

只用 XLA 时可安装 [requirements-mlir.txt](../requirements-mlir.txt)，并去掉 `--backend both`。
[示例程序](../tools/replay_attention.py)将两次点积、加性掩码和 softmax 一起导出到 `attention-run/`。

| 输入路径 | 生成方式 | 输出文件 |
| --- | --- | --- |
| `text/source.mlir` | JAX 导出的 StableHLO 文本 | `optimized.mlir` |
| `bytecode/source.mlirbc` | MLIR `write_bytecode` | `optimized.mlirbc` |
| `portable/source.stablehlo` | JAX `mlir_module_serialized` | `optimized.stablehlo` |

工具按文件内容识别格式，并保留可移植模块的目标版本。本例的 [JAX 导出](https://docs.jax.dev/en/latest/export/export.html)
版本为 1.13.1。请提取其中的 StableHLO 模块，外层的 JAX 序列化对象不能直接输入。
原生 MLIR 字节码针对这里固定的工具版本，另见 [StableHLO 兼容性约定](https://openxla.org/stablehlo/compatibility)。

结果目录包含改写后的模块、`certificate.lean` 和 `report.json`。传入测试数据时还会为两份图分别保存 XLA
优化后的 HLO 或 [IREE CPU](https://iree.dev/guides/deployment-configurations/cpu/) 的 VMFB 文件，也可以同时保留两者。
IREE 针对当前主机 CPU 编译。报告记录输入摘要、编译器版本、首处变化的坐标和字节、变化元素总数、有限数对的最大绝对差。
逐位比较在每个后端内独立完成，能区分正零和负零。更换 CPU、编译参数或版本后观测值可能变化。

## 接入自己的图

下面演示四个 f32 参数的普通 JAX 函数。建议在与改写器相同的环境中导出。

```python
from pathlib import Path
import jax
from jax import export
import numpy as np

def model(q, k, v, bias):
    g = q.shape[1] // k.shape[1]
    keys = jax.numpy.repeat(k, g, axis=1).swapaxes(-1, -2)
    p = jax.nn.softmax(q @ keys + bias, axis=-1)
    return p @ jax.numpy.repeat(v, g, axis=1)

# 可替换为实际的已缩放 Q、K，原始 V 和加性掩码。
rng = np.random.default_rng(8)
args = [rng.normal(size=(1, h, n, d)).astype(np.float32) for h, n, d in
        [(8, 3, 32), (2, 17, 32), (2, 17, 32), (1, 3, 17)]]
artifact = export.export(jax.jit(model))(*args)
Path("my.stablehlo").write_bytes(artifact.mlir_module_serialized)
np.savez("my.npz", **{f"arg{i}": x for i, x in enumerate(args)})
```

```sh
python tools/rewrite_attention.py my.stablehlo --inputs my.npz --out checked
python tools/rewrite_attention.py my.stablehlo \
  --candidate checked/optimized.stablehlo --check
```

NPZ 的键名按实际 `@main` 签名依次为 `arg0`、`arg1` 等。使用 pytree 或未使用的参数时，导出顺序可能与 Python 调用不同。
形状和类型必须一致，bf16 可用 `x.view(np.uint16)` 保存位模式。省略 `--inputs` 时只验证图改写。
`--candidate` 用于检查外部工具给出的最终文件，要求输入、输出格式和可移植版本一致。
`--check` 不发布文件。标准错误最后一行是 JSON。

| 退出码 | 含义 |
| --- | --- |
| 0 | 通过报告所列条件下的检查 |
| 1 | Lean 给出局部反例，下游仍可能掩盖这个差异 |
| 2 | 输入无效、范围不支持、验证或执行失败 |
| 3 | 分组点积需要显式接受 `--allow-same-inputs` |
| 4 | 实际编译后，所给样本的输出发生位变化 |

非零退出时不会发布结果目录。`--emit-lean` 只在标准输出打印可重放的证明。
下面两份图均通过类型检查，但改写被拒绝。第一条命令预期退出码为 1。

```sh
python tools/rewrite_attention.py examples/attention/source.mlir \
  --candidate examples/attention/tiled.mlir --emit-lean > counterexample.lean
lake env lean counterexample.lean
```

## 从文件到证明

1. [MLIR 构造器](../tools/attention_gate.py)生成候选文件。验证器在全新的 MLIR 环境里重新解析输入和实际输出。
   如有两阶段改写，还会单独校验实际生成的中间文件。
2. [匹配器](../tools/attention_match.py)核对维度、轴顺序、类型、SSA 使用关系和属性。
   选中的操作必须连续，内部临时结果只能用一次。在供比较的副本中，用一一对应的带类型标记代替改写区域。
   [读取器](../tools/attention_ir.py)逐项比较剩余的操作、参数、类型、属性、常量、嵌套归约体和返回值顺序，忽略调试位置。
   它还比较通用 MLIR 文本并记录摘要。
3. 各处改写分别生成 Lean 请求，内核检查全部结论的合取和公理依赖后才能发布。
   [示例报告](../examples/attention/grouped.json)记录图摘要、改写位置和结论。
   [证书](../examples/attention/grouped.lean)证明提取出的请求。复核提取过程时需用两份图重新运行验证器。
   MLIR 解析、上下文比较、后端编译和运行均在 Lean 证明之外。

仅支持一个公开静态单块 `@main`，张量各维须为正，周围仅允许受限的无副作用 StableHLO 操作。
改写涉及的操作数支持 `f32`、`bf16`、`f16`、`i8` 或 `i32`。
点积精度必须同时省略，或显式给出两项 DEFAULT。候选图必须保留原写法。
未知属性、控制流、自定义调用、指定点积算法、分片、共享临时值、目标区域不匹配和缺少最终阶段匹配都会被拒绝。
[测试](../tests/test_attention.py)还覆盖了等形状键值互换、归约体改变、正负零交换和返回值接错线。

### 默认的 `hoist`

源图用 `broadcast_in_dim [0,1,3,4]` 把 `[B,K,M,N]` 展开为 `[B,K,G,M,N]`，
再合并为 `[B,K*G,M,N]`，最后交换轴 2 和轴 3。[候选图](../examples/attention/hoist.mlir)
先做转置。`HoistRequest.correct_iff` 给出充要条件，`Correct.in_context` 允许任何相同的下游函数。
[交错复制的错误图](../examples/attention/tiled.mlir)将键头从整数除法 `q / G` 改成 `q % K`。
K 和 G 均大于 1 时，编号 1 的查询头就能区分两者。[反例证明](../examples/attention/tiled.lean)
用布尔元素否定对所有类型的等价声明。

### 可选的 `grouped`

在适用处先做提前转置，再消去支持的点积右侧的复制。把查询拆成 `[B,K,G,M,D]`，与 `[B,K,D,N]`
进行点积，最后合并 K 和 G。支持四维批点积，也支持 JAX 在批大小为 1 时导出的压缩、点积和
`transpose [2,0,1,3]` 序列。[SingleInputs](../StableHLO/GQAInline.lean) 和
[SameInputs](../StableHLO/GQADot.lean) 证明了**当区域入口张量相同**时每个收缩位置上的有序输入对相同。
要得到相同数值，仍需相同的求值过程。第一次点积发生数值偏差时，softmax 可能已经改变第二次点积的输入。

```sh
python tools/rewrite_attention.py attention-run/portable/source.stablehlo \
  --mode grouped --allow-same-inputs --inputs attention-run/inputs.npz \
  --backend both --check
```

在实测机器上该命令退出码为 4。若要保留差异样本供分析，显式增加 `--record-differences`，
并将 `--check` 换成 `--out grouped-analysis`。接受点积输入等价和允许样本数值差异是独立的两个决定。

## CPU 实测

使用 AMD EPYC 9654、JAX 0.8.2 和 IREE 3.15.0，三种格式给出
[相同的计数](../examples/attention/cpu/comparison.json)。被拒绝的负对照仅在专门的对照实验中执行。

| 23,296 个元素中发生位变化的个数 | XLA | IREE |
| --- | ---: | ---: |
| 提前转置 | 0 | 0 |
| 分组点积 | 12,501 | 0 |
| 被拒绝的交错键头 | 9,600 | 9,600 |

XLA 优化后的 HLO 中，转置从 [14 个头](../examples/attention/cpu/xla_source.hlo)
减为 [2 个头](../examples/attention/cpu/xla_hoist.hlo)。
[分组 HLO](../examples/attention/cpu/xla_grouped.hlo) 的点积输出为 `[2,182,26]` 和 `[2,182,64]`。

### 布局完全等价，编译后仍可能改变选择

[八项点积对照](../tools/replay_roundoff.py)用两个批次、四个查询头、两个键、宽度八，只做默认的提前转置。无需模型权重。

```sh
python tools/replay_roundoff.py --backend both --out roundoff-run
lake env lean roundoff-run/score.lean
python tools/rewrite_attention.py roundoff-run/source.mlir \
  --inputs roundoff-run/inputs.npz --backend both --out roundoff-checked
```

在实测主机上，最后一条命令返回 4，未创建结果目录。
第一个查询全为 1，第一个键的前三项为 `[2²⁴,1,−2²⁴]`，后五项为零。第二个键全零，偏置为 0.5。
值向量取前两个标准基向量，最大输出分量的下标直接指出选中了哪个键。

[分数证书](../examples/attention/roundoff/score.lean)证明精确总和为 1。
[两棵保持输入顺序的树](../StableHLO/RoundingOrder.lean)给出不同的结果。
每次加法都按 binary32 最近偶数舍入时，`(2²⁴ + 1) + (−2²⁴)` 的第一次加法恰好处于中点，舍入后最终得到 0。
`2²⁴ + (1 − 2²⁴)` 的括号内结果可精确表示，最后得到 1。
证明比较有限数值，排除溢出，并证明固定树的数值结果唯一。

| [实测程序](../examples/attention/roundoff/report.json) | 单独输出转置的键，变化元素数 | 第一个分数，源图 → 提前转置 | 最大分量下标，源图 → 提前转置 |
| --- | ---: | ---: | ---: |
| StableHLO 解释器 | 0 | 0 → 0 | 1 → 1 |
| XLA CPU | 0 | 1 → 0 | **0 → 1** |
| IREE CPU | 0 | 0 → 0 | 1 → 1 |

三列分别运行三个独立函数，避免给完整图增加诊断输出。XLA 的完整图中，首对输出约从
`[0.622459,0.377541]` 变为 `[0.377541,0.622459]`。
[源图 HLO](../examples/attention/roundoff/xla_attention_source.hlo)沿键的轴 3 收缩，
[改写后 HLO](../examples/attention/roundoff/xla_attention_hoist.hlo)沿转置后布局的轴 2 收缩。
仅凭 HLO 无法确定机器实际采用的累加树。[布局证明](../examples/attention/roundoff/hoist.lean)
适用于相同的下游求值函数，重新编译可能改变这一函数。

### 接入 Qwen2.5 的 24 层注意力

```sh
python -m pip install --only-binary=:all: -r requirements-minilm.txt
python tools/replay_qwen_attention.py --download --backend both \
  --save-inputs --out qwen-attention
site=qwen-attention/attention_26_26
python tools/rewrite_attention.py "$site/source.stablehlo" \
  --inputs "$site/inputs.npz" --backend both --check
```

[运行脚本](../tools/replay_qwen_attention.py)复用[缓存实验](qwen.zh-CN.md)的固定 INT8 ONNX 模型、提示、缓存目录和文件校验。
首次下载约 519 MB，默认短序列建议至少预留 7 GiB 内存。`--save-inputs` 在本地保存各静态形状下第 0 层的真实操作数，请妥善保管。
`--question` 替换主问题，`--max-new-tokens` 修改默认的 8 个词元上限。脚本会保留轨迹，请使用短提示。

适配器保留 2,568 个 ONNX 节点，分成 25 段由 ORT 执行。24 层分别调用 JAX 导出的 f32 注意力图。
它对照原模型检查已缩放的点积操作数和加性掩码。逐层测量时，比较后交回原注意力结果，核验 48 个缓存和 logits。
独立生成时每个图使用自己的词元和缓存。这次把 softmax 也交给后端编译，和[仅替换两次点积的实验](qwen.zh-CN.md)边界不同。

| 法国首都问题，192 次调用，709,632 个元素 | XLA | IREE |
| --- | ---: | ---: |
| JAX 源图和原始 ORT 不同 | 428,654 | 428,747 |
| 提前转置和同后端源图不同 | 0 | 0 |
| 分组点积和同后端源图不同 | 459,531 | 0 |
| 交错键头和同后端源图不同 | 294,911 | 294,911 |

[实测轨迹](../examples/attention/qwen.json)中，ORT 以及两种后端的源图、提前转置图和分组图均生成
“The capital of France is Paris.”。交错键头使两个后端的第一个词元从 785 变成 285。
另一条诊断提示 “What do you think of music?” 使 XLA 的首词在分组后从 “As”（2121）变成 “I”（40），
两者的 logit 差从 +1.4891 变到 −0.4111。IREE 保持 “As”，原始 ORT 预测 “I”。
这个例子由少量提示筛选而来，不能用来估算发生率。
