# 编译器冻结 Qwen 量化尺度后会发生什么？

[English](weights.md) · [实测记录](../examples/reciprocal/qwen.json) · [单字节证明](../examples/reciprocal/Byte.lean) · [离线小例子](divmul.zh-CN.md)

从 Qwen2.5-0.5B-Instruct 公开 BF16 权重重建 168 张投影矩阵。冻结尺度后，
XLA 让 **357,826,560 个字节中的 102 个**发生变化。仅替换其中按名称、输入、
输出排序的第一项，其他权重全部保留，提问 “How do you pronounce this word?”
时首词就从 “The” 变为 “To”。

## 复现

使用 Python 3.13、CPU 和新输出目录。两份固定版本权重及分词器合计约 1.51 GB，
仓库不含大权重。去掉 `--download` 可从已有的 `qwen-cache/` 离线读取。

```sh
lake build
python -m pip install --only-binary=:all: -r requirements-bf16.txt -r requirements-iree.txt
python tests/test_weights.py
python tools/replay_qwen_weights.py --download --backend both --out qwen-weights
lake env lean qwen-weights/Byte.lean
```

`--mode quantize` 只做编译与证明，`--mode weights` 还执行权重回填，`--mode activation`
只需要 ONNX 文件。可用 `--source FILE` 指定 BF16 文件、`--ordered FILE` 指定有序图。
`--reference DIR` 可对照 [lean-safetensors](https://github.com/shencebebetterme/lean-safetensors)
独立导出的 reciprocal32.json、division64.json、ideal.json，实测每项坐标、位模式、
原字节、新字节均一致。输出包括 StableHLO、XLA HLO、IREE Flow、VMFB、激活样本、
坐标、证明和生成轨迹。

脚本检查 [Qwen BF16](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775)
与 [ONNX 导出](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/tree/22942cb7d7ba4cc81bb4673549ca4d4614469b5e)
的文件大小和 SHA-256，重建[有序部署图](qwen-gather.zh-CN.md)后再次检查摘要。

## 全矩阵逐字节比较

每个 BF16 矩阵 W[N,K] 的绝对峰值为 m，导出尺度 s 等于 binary32(m / 127)。
计算后取最近偶数、限制到 [−127,127] 再转置为 i8[K,N]。每批六个同形矩阵分别使用
自己的尺度。JAX 共导出 28 批，XLA 和 IREE 读取相同 StableHLO，共编译 152 个产物。

| 取整前的运算 | XLA 差异项 | IREE 差异项 |
| --- | ---: | ---: |
| f32 W / s，动态 s | 0 | 0 |
| f32 W / s，冻结 s | 102 | 0 |
| 冻结 s 并加优化屏障 | 0 | 0 |
| 显式 f32 W × (1 / s) | 102 | 102 |
| f64 W / s，默认参数 | 316 | 0 |
| f64 W / s，保留 f64 | 316 | 316 |
| f64 W × 127 / m，保留 f64 | 130 | 130 |

IREE 3.15.0 默认 Flow 把 f64 除法降为 f32，传入
`--iree-input-demote-f64-to-f32=false` 可保留 f64。最后一行使用原始峰值，
报告中的 `ideal` 表示这项 binary64 对照。即使能精确展开 BF16，仍需指定尺度与商的舍入时机。

每个完整编译结果都要和主机算术对照逐字节匹配。稀疏回填有序图后，按原编译顺序重算
所有权重的 SHA-256，扫描确认没有新增[危险相邻对](census.zh-CN.md)。
每种不同结果分别在禁用优化的 ONNX Runtime CPU 从空缓存开始生成。发音提示下，
直接除法首词为 The (785)，倒数乘法为 I (40)，两种 binary64 对照均为 To (1249)。
法国首都提示的八个 token 在四种完整结果下均一致，但 logits 位模式不同。

## 两个独立的单字节对照

1. 第 0 层 down_proj，BF16 [32,2921]，有序 i8 [3415,32]，−64 → −63。
   发音提示下 23,296 个 i32 投影元素只有 25 个变化。给原投影第 32 列加上
   减过零点的激活，就能复现替换权重后整图的全部 logits 和 48 个缓存。
2. 独立实验只对一次预填充冻结实测尺度。第 7 层 down_proj 有 131,328 个 U8，
   [0,26,4405] 处的商从 3.5 变为略小的相邻值。零点 171 使 175 变为 174。
   冻结后的 XLA 与显式倒数一致，IREE 冻结、两端动态传参或加屏障均与原图一致。
   回填编译结果后，“Please repeat the word please exactly once.” 的首词从 I (40)
   变为 Please (5501)。单字节 ScatterND 独立复现所有 49 个输出。这是筛选 36 条
   提示后的诊断样本，其他 CPU 可能无法通过精确见证检查。

[Lean](../StableHLO/Reciprocal.lean)验证了 [18 类争议幅值](../examples/reciprocal/Weights.lean)
的正负舍入和[激活算例](../examples/reciprocal/Activation.lean)。
[ProjectionDelta](../StableHLO/ProjectionDelta.lean)证明固定零点时单坐标变化的通式。
文件提取、差异计数、编译策略、整图执行和 token 变化属于实测。这里 XLA 和 IREE
只执行量化器。本实验不能推出普遍的因果、质量或性能结论。
