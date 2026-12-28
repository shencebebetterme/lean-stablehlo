# What happens when a compiler freezes Qwen's weight scales?

[简体中文](weights.zh-CN.md) · [Recorded run](../examples/reciprocal/qwen.json) · [Lean proof](../examples/reciprocal/Byte.lean) · [Offline toy cases](divmul.md)

We reconstructed every signed weight byte in 168 Qwen2.5-0.5B-Instruct
projections from the public BF16 checkpoint. Freezing the 168 scales in
XLA changed **102 of 357,826,560** bytes. Changing just the first such
coefficient, with the others untouched, was sufficient to switch the
first word from “The” to “To” on “How do you pronounce this word?”.

## Reproduce

Use Python 3.13, a CPU and a new output directory. The two pinned
checkpoints and tokenizer need about 1.51 GB of downloads. No weights
are committed. Remove `--download` to require a populated `qwen-cache/`.

```sh
lake build
python -m pip install --only-binary=:all: -r requirements-bf16.txt -r requirements-iree.txt
python tests/test_weights.py
python tools/replay_qwen_weights.py --download --backend both --out qwen-weights
lake env lean qwen-weights/Byte.lean
```

`--mode quantize` stops after the compiler and proof checks. `--mode weights`
also runs deployment. `--mode activation` uses just the ONNX files. Pass
`--source FILE` for a local BF16 checkpoint or `--ordered FILE` for the
pinned qorder graph. Optional `--reference DIR` compares the sorted event
records in reciprocal32.json, division64.json and ideal.json with independent
[lean-safetensors](https://github.com/shencebebetterme/lean-safetensors) captures.
The recorded run checked every coordinate, bit pattern and pair of byte values.
Artifacts include StableHLO, optimized HLO, IREE Flow and VMFB, local
activation inputs, exact coordinates, proof sources and generation traces.

The inputs are [Qwen BF16](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775)
and [the ONNX export](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/tree/22942cb7d7ba4cc81bb4673549ca4d4614469b5e).
Both file sizes and SHA-256 digests are checked. The script rebuilds
[the ordered deployment](qwen-gather.md) and checks its digest too.

## A complete byte comparison

For each BF16 matrix W[N,K], let m be its absolute peak. The stored
scale s equals binary32(m / 127). We round to nearest even, clamp to
[−127,127] and transpose to i8[K,N]. JAX batches six equal-shaped
matrices at a time, with independent scales. Both backends consume
the identical StableHLO. We compiled 152 executables across 28 batches.

| Arithmetic before rounding | XLA changes | IREE changes |
| --- | ---: | ---: |
| f32 W / s, dynamic s | 0 | 0 |
| f32 W / s, frozen s | 102 | 0 |
| Frozen s behind optimization_barrier | 0 | 0 |
| Explicit f32 W × (1 / s) | 102 | 102 |
| f64 W / s, default backend settings | 316 | 0 |
| f64 W / s, preserve f64 | 316 | 316 |
| f64 W × 127 / m, preserve f64 | 130 | 130 |

IREE 3.15.0 demoted the default f64 division to f32 in Flow. Passing
`--iree-input-demote-f64-to-f32=false` retained f64. The last row uses
the original peak. It is named `ideal` in the reports and serves as a
binary64 comparison. Exact BF16 expansion alone does not specify where
an exporter rounds its scale and quotient.

We match each entire compiled output to a host arithmetic profile,
reconstruct its ordered deployment by sparse edits and verify the
SHA-256 of all matrices in compiler order. No variant reintroduces
an [unsafe adjacent byte pair](census.md). We run each distinct profile
once in ONNX Runtime CPU with graph optimizations disabled and an empty
cache. On the pronunciation prompt the first tokens were The (785)
for direct division, I (40) for reciprocal multiplication and To (1249)
for both binary64 profiles. The France prompt retained all eight
tokens in every full profile, although the logit bytes differed.

## Two independent one-byte controls

1. The first changed coefficient in sorted name, input and output order is
   layer 0 down_proj, BF16 [32,2921], ordered i8 [3415,32]. It goes from
   −64 to −63. Only 25 of 23,296 i32 dot outputs change on the pronunciation
   prompt. Adding the centered activation to column 32 of the original
   projection reproduces the edited graph on every logit and all 48 caches.
2. A separate diagnostic freezes the captured scale for one prefill only.
   On “Please repeat the word please exactly once.” layer 7 down_proj has
   131,328 U8 activation bytes. At [0,26,4405] the quotient moves from 3.5
   to its lower neighbor. Zero point 171 gives 175 → 174. XLA's frozen
   program and the explicit reciprocal agree. IREE's frozen program and both
   dynamic and barrier paths agree with the original. Injecting the compiled
   tensor changes I (40) to Please (5501). A one-byte ScatterND independently
   reproduced all 49 graph outputs. This prompt was selected after screening
   36 prompts. A different CPU can fail the exact witness check.

[Lean checks](../StableHLO/Reciprocal.lean) the midpoint arithmetic for both
signs of the [18 disputed magnitude classes](../examples/reciprocal/Weights.lean)
and [the activation](../examples/reciprocal/Activation.lean).
[ProjectionDelta](../StableHLO/ProjectionDelta.lean) proves the single-coordinate
formula under fixed zero points. Tensor extraction, event counts, compiler
policies, ORT execution and token changes are measured. Only the quantizers
run on XLA and IREE here. No general causal, quality or speed claim follows.
