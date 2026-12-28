# MiniLM on ONNX Runtime and XLA CPU

[中文说明](minilm.zh-CN.md) · [Measured results](../examples/minilm/banking77.json) · [Proof](../StableHLO/QKV.lean) · [Runner](../tools/replay_minilm.py)

**Would a compiler change which intent wins?** Replace 18 integer
projections in the released quantized MiniLM encoder, feed the new values
through every remaining attention and feed-forward block, and evaluate
the same 3,080 held-out BANKING77 queries. The test includes a
well-typed Q/K wiring error that Lean rejects.

## Reproduce it

Use Python 3.13, a CPU JAX installation and the repository's Lean toolchain.
The first command after setup runs the small search example.
The second runs the full experiment. Each output directory must be new.

```sh
lake build
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements-minilm.txt
python tools/replay_minilm.py --download --cache minilm-cache --out minilm-run
python tools/replay_minilm.py --download --cache minilm-cache \
    --banking77 --freeze --benchmark 101 --out /tmp/minilm-bank
```

Only missing pinned artifacts are fetched. Omit `--download` to work
offline. The [loader](../tools/minilm_inputs.py) checks size and SHA-256
before parsing on **every run**. The [small fixture](../examples/minilm/search.json)
has six hand-written queries and ten documents. In the
[recorded run](../examples/minilm/report.json), the wrong graph changed
the top document for five queries. The fixture has no accuracy labels.

The full run adds two CSV files. It uses the upstream tokenizer, 64 positions
per sentence and batches of 16. The last row repeats to pad the final
batch before dynamic quantization. Hashes and element counts include those
eight extra test rows. All search and classification results exclude them.

## What ran

```mermaid
flowchart LR
    A["ORT block input"] --> B["DynamicQuantizeLinear"]
    B -->|"u8, zero"| C["XLA signed QKV + correction"]
    B -->|"scale"| D["ORT channel scales + biases"]
    C -->|"three i32 results"| D
    D --> E["ORT attention, residual, FFN"]
    E -->|"next layer"| A
    E -->|"after layer 6"| F["Sentence vectors"]
```

| Variant | Execution of each Q/K/V triple | Role |
| --- | --- | --- |
| Reference | Three ONNX `MatMulInteger` nodes | Unmodified encoder |
| Original | Three signed dots and per-channel corrections | Validate the ONNX-to-XLA boundary |
| Fused | One wider signed dot, checked slices and corrections | Test the approved replacement |
| Swapped | Q/K return operands exchanged before corrections | Deliberately faulty control |

1. Run the unmodified ONNX graph on CPU with graph optimization disabled.
   Expose intermediate tensors in a second copy. Require identical final
   hidden bytes. This collects the reference projections and other
   boundary values for the current batch.
2. [Cut the graph](../tools/minilm_graph.py) into [seven ORT segments](../examples/minilm/partition.json)
   containing 957 of 975 nodes. The six gaps each hold three
   `MatMulInteger` nodes. Check that each triple shares the same
   [DynamicQuantizeLinear](https://onnx.ai/onnx/operators/onnx__DynamicQuantizeLinear.html)
   activation and scalar zero point. Read the actual `[input,output]`
   int8 weights and verify their per-output zero points are all zero.
   Recompute all 7,077,888 first-batch projection values with NumPy int64
   to check the ONNX result independently of both byte-dot backends.
3. Lower a JAX projection to StableHLO. The [gate](../tools/fuse_qkv.py)
   proposes a replacement, verifies the serialized MLIR, re-extracts both
   programs and replays its Lean certificate. The gate never releases the
   swapped graph. The test harness creates that control separately and
   requires its negative certificate before executing it.
4. Compile all three texts with XLA CPU. For each variant, execute seven
   segments alternating with six XLA calls. Each later segment consumes
   **that variant's own results**. Original and fused executions must match
   all 45 observed ONNX boundary tensors byte for byte on every batch.
   Downstream re-quantization can amplify differences in the control.

### Inspect the compiler artifacts

| Artifact | Source | Fused | Negative control |
| --- | --- | --- | --- |
| JAX / StableHLO | [Original](../examples/minilm/original.mlir) | [Packed](../examples/minilm/fused.mlir) | [Swapped](../examples/minilm/swapped.mlir) |
| Optimized XLA CPU | [Three dots](../examples/minilm/original.hlo) | [One dot](../examples/minilm/fused.hlo) | Generated locally |
| Lean | [General theorem](../StableHLO/QKVContext.lean) | [Preservation](../examples/minilm/fused.lean) | [Refutation](../examples/minilm/swapped.lean) |

These files use a single reusable module with weight arguments. To replay
its certificates without downloading a model, run the following.

```sh
python tools/fuse_qkv.py examples/minilm/original.mlir --function qkv \
    --candidate examples/minilm/fused.mlir --emit-lean
lake env lean examples/minilm/fused.lean
lake env lean examples/minilm/swapped.lean
python3 scripts/replay.py
```

With `--freeze`, JAX instead lowers six separate modules with the trained
weights as constants. Each gets its own MLIR check, proof replay and CPU
executable. They share the same numeric Lean request. A `.weights.mlir`
file **contains model parameters**. Keep these local. Only the reusable
argument-based example and small reports are tracked here.

On our CPU, the reusable fused HLO contains one concatenate and three
weight reductions. In all six specialized modules XLA materialized constant
weights and removed those operations. Each triple of `s32[1024,384]` dots
became one `s32[1024,1152]` dot. The multiply count stayed the same.

## BANKING77 results

| Observed quantity | ONNX reference | XLA original | XLA fused | Q/K swapped |
| --- | ---: | ---: | ---: | ---: |
| Changed integers among 1,366,032,384 | 0 | 0 | **0** | 1,290,088,168 |
| Changed values among 75,890,688 final floats | 0 | 0 | **0** | 75,890,688 |
| Nearest-neighbor changes among 3,080 queries | 0 | 0 | **0** | 2,567 |
| Changed predicted intents | 0 | 0 | **0** | 2,628 |
| Correct intents | 2,606 | 2,606 | **2,606** | 437 |
| Accuracy in this experiment | 84.61% | 84.61% | **84.61%** | 14.19% |

For downstream analysis, mean-pool the unmasked hidden states and normalize
in float64. The neighbor diagnostic searches within each test embedding
set with the query itself excluded. The intent trial separately builds
a **fixed index** using the original ONNX encoder on 10,003 training
sentences. Sum unit vectors within each of 77 categories and normalize
each sum. Predict the closest training centroid by cosine similarity.
Only the test query encoder changes between runs. This is a local method
for measuring rewrite impact. Model quality in other evaluation protocols
can differ.

The [recorded report](../examples/minilm/banking77.json) includes input
hashes, per-layer changes, software versions and compiler diagnostics.
The reference, original and fused hashes matched on the following
little-endian row-major streams.

| Stream in batch order | SHA-256 |
| --- | --- |
| Layer order, then Q, K, V, i32 | `46334da79756fbb51e449526b07c898f093761cf9dd9f14fe736ab7feab84f22` |
| Final hidden states, f32 | `c6b805d3286e5b5428ca08df1c961c5c1a00018a09dac207a9a7d8e6c24b362e` |

The optional first-layer timing on one AMD EPYC 9654 host with affinity
limited to eight logical CPUs had medians of 2.542 ms original and
2.466 ms fused. The 95th percentile rose from 2.909 to 3.191 ms.
The harness alternates order, warms up five times and
synchronizes 101 executions per variant with inputs resident on the CPU
device. It excludes compilation, data transfers and the remaining graph.
Absolute latency varies by machine and load. No end-to-end speedup follows
from these timings.

## Bring a matching token batch

```sh
python tools/replay_minilm.py --cache minilm-cache \
    --inputs ids.npz --sample sample.npz --out /tmp/minilm-cross-check
python tools/replay_minilm.py --cache minilm-cache \
    --full-inputs test.npz --out /tmp/minilm-stream
```

- `--inputs` takes one batch, with exactly `input_ids`, `attention_mask`
  and `token_type_ids` as same-shaped int64 arrays `[B,S]`, `1 ≤ S ≤ 256`.
  `--full-inputs` splits these into groups of 16 with final-row padding.
  A different grouping can change dynamic quantization.
- `--sample` optionally checks all bytes of the first batch's layer-zero
  query. Supply `a` (u8), `a_zero` (u8 scalar), `b` (i8 in ONNX orientation),
  `b_zero` (i8 vector), `expected` (i32) and `node` (scalar string) in NPZ.
  `--expected-hidden-sha256` optionally pins the whole padded f32 stream.
- `--save-embeddings` exports local sentence vectors without padded rows.

## Proof and runtime boundary

The [integer contract](qkv.md) handles signed byte dot products, arbitrary
legal i32 reduction schedules and the unsigned activation correction.
[`CorrectAffine.in_context`](../StableHLO/QKVContext.lean) permits repeated
calls with different weights and data-dependent activations inside any
unchanged deterministic function. It assumes a kernel that realizes the
formal schedules and per-channel correction. The Lean theorem covers all
such inputs and contexts. Checking that the actual partition, JAX wrapper,
MLIR extraction, compiler, runtime, quantizer and floating-point operations
meet those assumptions remains external. The experiment checks one model
and workload. A different CPU can use different floating-point kernels or
[intermediate U8S8 saturation](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).
An integer or boundary mismatch aborts the positive replay.

## Attribution

- [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41)
  under Apache 2.0, using `tokenizer.json` and
  `onnx/model_qint8_avx512_vnni.onnx`. The graph's original scale,
  bias and attention computations stay in ORT.
- [PolyAI BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data)
  under [CC BY 4.0](https://github.com/PolyAI-LDN/task-specific-datasets/blob/57ec275d8078af65b7731c2a98be812d844a6d6b/LICENSE).
  Casanueva et al., [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807).
  The runner tokenizes the original train and test CSV rows in file order.
  Published results contain aggregate measurements and hashes.
