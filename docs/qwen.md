# Qwen2.5 on CPU

[简体中文](qwen.zh-CN.md) · [Measured results](../examples/gqa/qwen.json) · [Runner](../tools/replay_qwen.py)

An inference compiler has two separate questions to answer. Can it reuse
the old head expansion when appending to a cache? Can it remove the
expansion altogether by changing how the dot is batched? The first
transformation preserves live values under a state invariant. The second
preserves each ordered operand pair, leaving the numerical evaluator as
a separate obligation. Both matter for greedy generation.

For a different compiler boundary, [export both products and softmax
together](attention.md) and validate the resulting portable StableHLO
on XLA and IREE. The measured tokens depend on this boundary.

## Reproduce without weights

Use Lean 4.35.0 via Elan and Python 3.13 from the repository root.

```sh
lake build
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-mlir.txt
python tools/replay_gqa.py
lake env lean examples/gqa/score.lean
python scripts/replay.py
```

[One recorded score](../examples/gqa/score.lean) contains just 64 input
pairs. The [offline replay](../tools/replay_gqa.py) regenerates its exact
proof, puts those inputs into one nonzero row and one nonzero column of
the original prefill shapes and runs both graphs. The artifact contains
intermediate values. It needs no model, prompts or network access.

| Engine on AMD EPYC 9654 | [Repeat K](../examples/gqa/prefill_original.mlir) | [Grouped](../examples/gqa/prefill_grouped.mlir) |
| --- | --- | --- |
| StableHLO interpreter | `0x42298a62` | `0x42298a62` |
| XLA CPU | `0x42298a62` | `0x42298a64` |
| Unique nearest binary32 to the exact sum | `0x42298a63` | `0x42298a63` |

The optimized HLO changes a [14 × 26 × 26 batched result](../examples/gqa/cpu/prefill_original.hlo)
to [2 × 182 × 26](../examples/gqa/cpu/prefill_grouped.hlo) and removes
the broadcast. The exact machine instruction sequence is outside the
measurement. The test allows different CPU results across backends.

## Run the 24-layer model

```sh
python -m pip install --only-binary=:all: -r requirements-minilm.txt
python tests/test_qwen.py
python tools/replay_qwen.py --download --cache qwen-cache --out qwen-run
```

Use a new output directory for each run. The shared model dependencies
include ONNX, ONNX Runtime and Tokenizers. The first download is about
519 MB. Allow at least 7 GiB of free RAM for this short run. Without
`--download` all four files must already be present with the
[exact sizes and SHA-256 digests](../tools/qwen_inputs.py).
The runner saves a compact `summary.json`, per-step hashes and local
errors in `report.json`, plus MLIR, optimized CPU HLO and Lean proofs
for each static specialization. `--save-witness` also stores local operand
arrays when the two XLA plans disagree on the first token.

- `--cache-only` checks the primary request and skips product experiments.
- `--question` replaces the primary user message. `--no-diagnostic` omits
  the additional fixed sensitivity test.
- `--capacity 64 --max-new-tokens 8` are the defaults. Reserve room for the
  entire prompt plus all but the last generated token. Use short sequences.
  The harness retains reference traces and specializes the products by shape.

The [pinned community export](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/tree/22942cb7d7ba4cc81bb4673549ca4d4614469b5e)
uses `onnx/model_int8.onnx`. The [upstream model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
lists Apache-2.0. We distribute no model weights. The runner checks the
[configuration](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/blob/22942cb7d7ba4cc81bb4673549ca4d4614469b5e/config.json)
and restricts the graph adapter to this export. Attention and caches
here use f32, with dynamically quantized projections.

## Generation and controls

The fixed template has one newline after the last line. Tokenization adds
no special tokens. Each plan starts with 48 empty buffers, uses batch
size one, an all-ones attention mask, consecutive positions and raw-logit
argmax without a penalty or sampling. EOS IDs are 151645 and 151643.

```text
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
What is the capital of France?<|im_end|>
<|im_start|>assistant
```

| Experiment | France, 26-token prefill and 7 decode calls | “How do you pronounce this word?”, prefill |
| --- | --- | --- |
| Unmodified ONNX Runtime CPU | The capital of France is Paris. | The |
| XLA cache rebuild and incremental update | Same bytes at all checked boundaries | The |
| Tiled KV heads | First token 99572 | First token 101325 |
| XLA repeated RHS in 48 products | Same generated IDs | The |
| XLA grouped products | Same generated IDs | To |
| Tiled grouping in the products | First token 14374 | First token 220 |

Each row follows its own token and cache history. For France the reference
IDs are `[785,6722,315,9625,374,12095,13,151645]`. The final token is a stop
marker. The second question was selected from a search over nine prompts
of length 26 and exposes a sensitivity case. It gives no estimate of frequency.
The “The” minus “To” margin changed from +0.21159 to −0.09873.
These results use ONNX Runtime 1.24.4 CPU with graph optimizations off
and JAX/jaxlib 0.8.2. Different kernels may produce different observations.

The [graph adapter](../tools/qwen_graph.py) first checks the instrumented
graph against an untouched executor on every logit and all 48 returned
buffers. It schedules live ONNX nodes by data dependency and type-checks
each segment. The [CPU bridge](../tools/qwen_kernels.py) inserts actual
XLA outputs before the next ONNX segment.

### Incremental cache

The [GQA convention](https://github.com/huggingface/transformers/blob/v4.43.4/src/transformers/models/qwen2/modeling_qwen2.py#L149)
maps query head `q` to `q // 7`. Broadcasting with the axes reversed
instead reads `q % 2`. With 14 query heads this misroutes heads
1, 3, 5, 8, 10 and 12. The negative control has identical input and output
types. Lean supplies a [one-hot witness](../examples/gqa/cache_tiled.lean).

Across all layers, 25 ORT segments exchange actual key and value
blocks with 24 XLA calls. The CPU program treats K and V as two independent
lanes. It updates a compact `[2,2,C,64]` buffer. The [reference](../examples/gqa/cache_original.mlir)
expands the entire updated buffer to `[2,14,C,64]`. The
[candidate](../examples/gqa/cache_incremental.mlir) writes only the
expanded incoming block into an existing view at the same cursor. The
bridge slices the live prefix before resuming attention.

The [trace theorem](../StableHLO/KVCache.lean) assumes both prefixes
encode the same history and the cursor is its length. Each append must
fit. [StableHLO dynamic_update_slice](https://github.com/openxla/stablehlo/blob/v1.13.5/docs/spec.md#dynamic_update_slice)
would otherwise clamp the cursor, possibly overwriting a live slot.
The runner checks bounds and validates both prefixes. Unused tails can
differ. A stale view or a downstream consumer of unused slots invalidates
the transformation. [CacheRequest](../StableHLO/GQACache.lean) specializes
the theorem to the requested dimensions and head route.

For France, 243 boundary tensors × 8 calls × 2 correct paths gave 3,888
byte comparisons, including all logits, compact caches and head expansions.
At capacity 64 the observed decode broadcast changes from [64 slots](../examples/gqa/cpu/cache_original.hlo)
to [one](../examples/gqa/cpu/cache_incremental.hlo). The original dynamic
ONNX graph expanded 27 through 33 live slots per step. Keeping the
expanded view alongside 1.5 MiB of compact cache adds 10.5 MiB at this
capacity. Buffer copying, host transfers and the harness checks cost time.
These counts describe work and storage. No throughput claim follows.

### Compact products

For QKᵀ and probability × V, the [rewrite](../StableHLO/GQADot.lean)
maps `[B,H,M,D]` to `[B,K,G,M,D]` with `H=K*G`. It batches over `[B,K]`,
keeps G free, contracts D with the compact RHS `[B,K,D,N]` and flattens
the result back to `[B,H,M,N]`. The theorem identifies the ordered pair
at **each** contracting index. Equal numerical outputs require a common
evaluator. See the [StableHLO dot specification](https://github.com/openxla/stablehlo/blob/v1.13.5/docs/spec.md#dot_general).

This experiment keeps the original ONNX concatenations. It directs
the key transpose, scalar multiplication and time-length read to the
compact key, then replaces the two products per layer between 49 ORT
segments. In an additional isolated run it checks the original scaled
operands, runs both XLA dots side by side and reinserts the original ORT
result after each measurement. All logits and returned caches must then
match exactly. With identical operands, 32 of 384 product calls differed
in at least one bit on the France prompt. There were 24 such calls out
of 48 on the diagnostic prompt.

## One scalar, two independent interventions

The [bisection proof](../StableHLO/Intervention.lean) works for any
deterministic finite pipeline whose two complete plans yield different
labels. First exchange whole sites, then replace flattened results within
one site. It finds two adjacent hybrid executions with identical operands at
that site and one different result scalar, even when the label changes back.
It makes no minimality or monotonicity assumption.

On the diagnostic, the [search](../tools/qwen_intervention.py) used 24
hybrid executions. The first four products used grouping. At layer 2
(zero-based), the first 5,163 scores also used grouping. Swapping the next
scalar at `[batch=0,head=7,query=16,key=15]` changed “The” to “I”. The
suffix used repeated products. These are distinct from the two full plans.

Two [full-model controls](../tools/qwen_rounding.py) then tested a fixed
coordinate, with the original ORT graph as reference.

1. Add one [ScatterND](https://onnx.ai/onnx/operators/onnx__ScatterND.html)
   after that QKᵀ and check the original score tensor and the entire modified
   tensor. Writing back the old score must reproduce all outputs. Changing
   `0x42298a62` to the exact dot's nearest binary32 `0x42298a63` changed
   17 softmax outputs and 52 PV entries. All 23,296 activation codes and
   zero point 73 stayed fixed. The output projection's quantizer scale
   increased from `0x3c7ad808` to `0x3c7ad809`. The token became “I”.
   A score of `0x42298a64` restored the original scale and “The”.
2. In a fresh copy of the graph, leave every score untouched and supply
   only the observed activation scale. All logits and all returned KV bytes
   matched the corresponding single-score intervention for each tested value.

The [binary32 proof](../StableHLO/Binary32.lean) represents finite
[IEEE single-format values](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_math.html)
in units of 2⁻¹⁴⁹. It computes the dot in units of 2⁻²⁹⁸ and proves its exact
value is `381771419335326403 / 9007199254740992`. Strict midpoint bounds
and monotonicity prove the candidate is closer than **every other finite
encoding**. The checker covers positive interior results away from ties.
A compiler may round during accumulation. The experiment makes no claim
that a particular backend is required to round this dot just once.

## Check your own MLIR

```sh
python tools/fold_gqa.py examples/gqa/cache_original.mlir --allow-live-prefix --cursor 26 > /tmp/cache.mlir
python tools/fold_gqa.py examples/gqa/prefill_original.mlir --allow-same-inputs > /tmp/grouped.mlir
python tools/fold_gqa.py examples/gqa/prefill_original.mlir --emit-lean > /tmp/Grouped.lean
lake env lean /tmp/Grouped.lean
python tools/fold_gqa.py examples/gqa/cache_original.mlir --candidate examples/gqa/cache_tiled.mlir
```

The last command returns 1. The [gate](../tools/fold_gqa.py) verifies the
exact serialized MLIR pair, reconstructs the request and replays its Lean
theorem before emitting any graph. Both inputs must follow the
[standalone @main grammar](../tools/gqa_mlir.py) with positive static
extents. Cache positions use a scalar i32. Dot precision must be two
DEFAULT entries. Extra operations, encodings and unsupported attributes
are rejected. `--cursor` checks one proposed position. Callers must enforce
the invariant at every actual invocation.

Exit 0 means success, 1 a proven counterexample, 2 unsupported input or
failed replay and 3 a withheld graph pending the matching contract flag.
`--emit-lean` prints the certificate alone, also for a rejection.
Negative programs run only as explicit local test controls.

Lean verifies index semantics, cache traces, the isolation theorem and
the supplied exact dot. The parser, ONNX adapter, observed activations,
compiler, CPU, tokenizer and generation are empirical or trusted parts
of this demonstration. CI checks a [local model](../tests/test_qwen.py)
without downloads. Manual workflow input `qwen` runs the pinned experiment.
