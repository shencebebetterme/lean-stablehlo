# Qwen2.5 through two CPU compilers

[简体中文](qwen-gather.zh-CN.md) · [Validator and proof boundary](gather.md) · [Measurements](../examples/gather/qwen/summary.json) · [Inspectable compiler output](../examples/gather/qwen/)

A deployment of **Qwen2.5-0.5B-Instruct INT8** explicitly gathers its
activation channels at 96 places to avoid saturating adjacent products.
What happens when the backend supports exact signed dot products?
We moved the permutations into constant weights and packed projections
that consume the same activation. This changes the executable and its
parameter ABI. Two different CPU compilers ran both versions in all
24 layers, including every decode step.

## Run the model

Use Python 3.13 and a fresh output directory. The first run downloads
about 520 MB. Delete `--download` to require only the local cache.

```sh
lake build
python -m pip install --only-binary=:all: -r requirements-minilm.txt -r requirements-iree.txt
python tools/replay_qwen_gather.py --download --backend both --save-sites --out qwen-gather
```

The [pinned model](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/tree/22942cb7d7ba4cc81bb4673549ca4d4614469b5e)
uses the same prompt and greedy decoder as the [cache experiment](qwen.md).
The [adapter](../tools/qwen_ordered.py) rebuilds the ordered graph from
the public model and [two swap sequences](../examples/gather/orders.json).
These reproduce the [qorder deployment](https://github.com/shencebebetterme/lean-quantization/tree/de91896872c5d38e87202fe21a386485e89b25cf/examples/qwen).
No second repository is needed to run this experiment. With access to
the deployment, pass `--ordered /path/to/perm.onnx` to read it directly.
Both paths must give the same serialized ONNX SHA-256.

```text
stock     41834041ab1b29eff9fc592f1a29a1844133aea35832ea9fa91682be13016100
ordered   f61d60c24759a3e10e814e873fc44601f9364bf41fc06cec486ac2285a127ef6
```

`--question` changes the user message inside a fixed ChatML template.
For this tapped CPU experiment the input, including chat markup, is
limited to 128 tokens. `--max-new-tokens` accepts 1–32, default 8.
A local `report.json` includes token IDs, parameter hashes, all step
digests and the pair audits. `--save-sites` also retains weights and
real activations for layer 0 QKV, layer 0 gate/up and layer 3 output.
Keep these files local if your inputs are sensitive.

## What changed

| Repeated in each layer | K | Output widths in port order | Dots before → after |
| --- | ---: | --- | ---: |
| Query, key, value | 896 | 896, 128, 128 | 3 → 1 |
| Attention output | 896 | 896 | 1 → 1 |
| Feed-forward gate, up | 896 | 4,864, 4,864 | 2 → 1 |
| Feed-forward down | 4,864 | 896 | 1 → 1 |

1. Match one private last-axis Gather and its `MatMulInteger` consumers.
   Check that they share the `DynamicQuantizeLinear` result, scalar
   zero point and index table, with signed immutable weights and zero
   weight offsets. Replace these explicit boundaries only. The other
   3,096 ONNX nodes run in 97 ONNX Runtime CPU segments.
2. Export the matched arithmetic as standalone JAX portable StableHLO.
   The validator reads both artifacts back, checks all SSA paths and
   replays [a shape-specific Lean theorem](../examples/gather/qwen/gate_up.lean).
   Two frame sizes and four families give eight templates.
3. Check 357,826,560 distinct signed weight bytes and 304,128 sums at
   each frame size with the compiled Lean predicate. Splitting the
   packed bank by output port and transposing back to ONNX order
   restores the SHA-256 of **all 168 stock matrices**.
4. Compile both versions with XLA and IREE LLVM CPU, 32 executables
   in total. Each path independently feeds its own outputs back to ORT
   and consumes its own tokens and KV cache. Graph optimizations in ORT
   are disabled. Compare every retained boundary against a tapped
   ordered model, and check the taps preserve all model outputs.

The exported modules go from **168 dots to 96**. The 168 weight
reductions are precomputed. Removing the 96 activation Gathers eliminates
4,712,448 bytes of logical Gather results for 26 prompt tokens, then
181,248 bytes per decode input. These are tensor sizes. Peak memory,
traffic and latency depend on the compiler and execution strategy.

For the gate/up prefill, inspect the [source](../examples/gather/qwen/source.mlir)
and [target](../examples/gather/qwen/optimized.mlir) decoded from the
portable artifacts. On the recorded EPYC 9654 run the optimized
[XLA source HLO](../examples/gather/qwen/xla_source.hlo) had one Gather,
two reductions and two dots. The [packed HLO](../examples/gather/qwen/xla_packed.hlo)
had one dot and two slices. IREE's [six Flow dispatches](../examples/gather/qwen/iree_source.flow.mlir)
became [four](../examples/gather/qwen/iree_packed.flow.mlir), including
**two `slow_memcpy` dispatches**. The reported changes are structural.
The run saves the actual VMFB binaries for the host CPU. The checked-in
text omits source locations or shortens local paths and trims trailing space.
VMFB hashes identify one build. Different CPU features, filenames or
source locations can change them.

## What survived generation

> What is the capital of France?

| Run on each compiler | Prefill logits with changed bits | First token | Greedy answer |
| --- | ---: | ---: | --- |
| Ordered projections | 0 | 785 | The capital of France is Paris. |
| Packed projections | 0 | 785 | The capital of France is Paris. |
| Only layer 0 QKV uses stale weights once | 3,950,335 / 3,950,336 | 785 | The capital of France is Paris. |
| Only layer 3 attention output uses stale weights once | 3,950,336 / 3,950,336 | 49000 | France's capital is Paris. |

For each positive run, **10,036,224** integer projection results and
**4,624** boundary tensors matched byte for byte, including the logits
and all 48 present-cache tensors at each of eight steps. The stock and
ordered ORT traces had identical IDs and hashes on this CPU.

The two faults preserve the target ABI and all row sums. Each deliberately
bypasses a validation refusal for just one prefill call. Every subsequent
decode call uses checked weights. In the second case, the first-step
logit difference `The − France` changed from +5.842424 to −0.239239.
An isolated [Lean witness](../examples/gather/qwen/stale_output3.lean)
predicts 1 versus 4 for a pulse at input index 115. Both compilers
reproduce it. Checking only generated text would miss the first fault.

## Which lowering is safe?

A permutation can turn a safe adjacent-pair order into an unsafe one.
The [pair scan](../StableHLO/GatherPair.lean) checks all 178,913,280 pairs
in each interpretation. Indices below start at zero.

| Parameter order and activation bytes | Unsafe pairs | Affected rows | Affected groups |
| --- | ---: | ---: | ---: |
| Ordered weights, raw u8 | 0 | 0 | 0 |
| Packed weights, raw u8 | **715** | 539 | 76 |
| Packed weights, centered at 128 | 0 | 0 | 0 |

At layer 3, down projection, prompt row 25 and port channel 62,
K indices 2,246 and 2,247 both hold the zero point 253. With packed
weights −7 and −127 the uncorrected raw pair sums to −33,902. A signed
word clips it to −32,768 before zero-point subtraction. The modeled
result changes from **6 to 1,140**. The observed signed XLA and IREE
outputs were 6. See a [four-term kernel replay](../examples/gather/Saturation.lean)
and the separate [oneDNN hardware trace](https://github.com/shencebebetterme/lean-quantization/blob/de91896872c5d38e87202fe21a386485e89b25cf/examples/onednn/Qwen.md).
For the latter execution model the [producer-side fold](https://github.com/shencebebetterme/lean-quantization/blob/de91896872c5d38e87202fe21a386485e89b25cf/examples/onednn/Deployment.md)
retains safe consumer order by moving 24 permutations across SwiGLU.
The pass here stays inside the integer projection boundary.

Replay a real gate/up site with the standalone CLI. The two invocations
differ in their declared requirement on a possible 16-bit intermediate.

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

The first site contains a single unsafe raw pair among 4,358,144 pairs.
Row 1,486 at K = 646 has weights −127 and −7. Two bytes of 255 give
−34,170. The [rejection proof](../examples/gather/qwen/raw_pair.lean)
uses this local witness. The pair scan does not establish which
instructions a compiler selected.

Proof coverage ends at the extracted integer rows, their permutation,
correction and selected signed-word check. ONNX matching, generation of
the JAX fragment, serialization, native evaluation, CPU compilation,
graph scheduling and autoregressive measurements are outside the kernel.
No claim is made for arbitrary ONNX graphs or floating-point rewrites.
