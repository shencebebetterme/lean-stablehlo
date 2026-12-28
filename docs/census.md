# Which projections can safely use saturating i16 pairs?

[简体中文](census.zh-CN.md) · [Validated lowering](../tools/lower_pairs.py) · [Proofs](../StableHLO/GatherCensus.lean) · [Qwen measurements](../examples/census/qwen/summary.json)

A backend may want to multiply unsigned activation bytes by signed weight
bytes and add adjacent products into signed 16-bit words. Can a compiler
also fold a channel permutation into the weights? The answer can depend
on a single pair of coefficients.

On Qwen2.5-0.5B-Instruct INT8, one layer changed **one of 23,296 integers**
in a prefill projection. Both XLA and IREE CPU changed the first token
from “The” to “To”. Restoring the safe order recovered every bit. This
experiment explicitly requests pair saturation in StableHLO. The ordinary
wide dots on the same two compilers agreed with the exact reference.

## Run a counterexample without downloading a model

Use Python 3.13 and new output directories. For XLA alone, install
`requirements-mlir.txt` and omit `--backend both`.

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

The first channel contains 127 positive pairs with sum 129 and 128
negative pairs with sum −129, followed by two zero coefficients. Every
one of those **255** nonzero pairs clips on the all-255 input. Their errors
cancel exactly. Both compilers produce the following four i32 outputs
at zero point 255.

| Row | U8 activation | Output | Count used |
| --- | --- | ---: | ---: |
| 0 | all 0 | 32,895 | anchor |
| 1 | all 255 | **0** | anchor |
| 2 | 255 in lanes 0–507 | 32,768 | 254 |
| 3 | 255 in lanes 508–511 | 127 | 1 |

The compiled decoder recovers **[255, 254, 0]** across all three channels.
Automatic lowering retains the Gather and produces the exact outputs.
To force elimination, add `--policy packed`. The command below exits **3**
and emits a Lean counterexample. It never publishes the unsafe program.

```sh
python tools/lower_pairs.py "$s" --weights census-run/weights.npz \
  --policy packed --emit-lean > refused.lean
lake env lean refused.lean
```

## Apply the gate to a standalone graph

The [source contract](gather.md) is a common last-axis permutation
followed by one or more affine U8 × S8 projections using centered i8 dots.
The input is static U8 [B,M,K], with a scalar U8 zero point and symmetric
S8 weights [N,K] in `w0`, `w1`, … of an NPZ. This pass requires positive
even K up to 65,534. It accepts text, MLIR bytecode and JAX portable artifacts.
The candidate has one [sum N,K] bank and an i32 row-sum vector. It returns
the original result ports in order.

* `--policy packed` moves the permutation into every weight row and
  eliminates the Gather. `--policy ordered` fuses the matrices while
  keeping the original coefficient order and one activation Gather.
* The default `auto` checks both physical banks and prefers packed when
  safe. If neither passes, use the [exact signed-dot path](gather.md).
  The automatic policy only selects an already safe layout.
* `--out` writes `lowered.<suffix>`, `parameters.npz` with `bank` and
  `sums`, `plan.json`, `certificate.lean` and a digest report to a fresh
  directory. `--candidate` rechecks the program and actual NPZ bytes.
  With `--inputs`, both programs must agree with an independent i64
  calculation. Exit 2 rejects malformed or unsupported input, 3 reports
  unsafe pairing and 4 blocks a measured execution difference.
* For diagnosis, run `python tools/replay_census.py --source SOURCE --weights WEIGHTS --backend both --out diagnostic`.
  It specializes a new probe graph to the extracted order, widths and
  weights. It deliberately runs refused templates. Use `lower_pairs.py`
  when releasing a validated program. Compile only trusted files.

## Why the probes characterize all inputs

For physical pair i, compute `pᵢ = x[2i]w[2i] + x[2i+1]w[2i+1]`.
The target computes `sum(clamp(pᵢ, −32768, 32767)) − z·sum(w)`. Two
[StableHLO slices](https://openxla.org/stablehlo/spec#slice) with stride
2 precede i32 products, [clamp](https://openxla.org/stablehlo/spec#clamp),
conversion to i16 and back, and a zero-seeded i32 sum. For any U8 inputs
the pair fits exactly iff `abs(w[2i]+w[2i+1]) ≤ 128`.

Set z to 255. An active window sets 508 consecutive bytes to 255
(or fewer in the final window) and all others to zero. Every unclipped
contribution and the correction vanish modulo 255. Both saturation
endpoints have residue 127, and `−2 × 127 ≡ 1 mod 255`. A window contains
at most 254 pairs, so the residue uniquely determines its count.
The decoder sees only the i32 projection matrix. With StableHLO's signed
[remainder](https://openxla.org/stablehlo/spec#remainder) it computes
`rem(510 − 2·rem(y,255),255)` before summing the window rows. This is
safe even for INT32_MIN. The first two rows fix the endpoints of the
[ONNX dynamic quantizer](https://onnx.ai/onnx/operators/onnx__DynamicQuantizeLinear.html).
Its binary f32 input is −255 or 0 and its measured scale is 1.

The [pair semantics](../StableHLO/GatherNarrow.lean) prove exact i32
products, reduction and correction, including when the clamp activates,
for arbitrary binary reduction trees and input permutations of the pair
terms. [Request.Lowered](../examples/census/ordered.lean) gives the original
affine result on every lane given the verified byte mapping and a successful
scan of the chosen bank. [Census.complete](../StableHLO/GatherCensus.lean)
proves that matching wide results on the windows is equivalent to matching
on **every U8 activation and zero point** for this pair model.
[Request.Counted](../examples/census/decoder.lean) relates observed counts
to the native scan and per-channel exactness. The observation hypothesis
requires the specified physical windows, clipped arithmetic and reduction
inputs. The theorem cannot identify an unknown hardware algorithm.

## Reproduce the full Qwen experiment

```sh
python -m pip install --only-binary=:all: -r requirements-minilm.txt -r requirements-iree.txt
python tools/replay_qwen_census.py --download --backend both --save-sites \
  --prove-bytes --out qwen-census
a=qwen-census/layer7
python tools/lower_pairs.py "$a/source.stablehlo" --weights "$a/weights.npz" \
  --inputs "$a/inputs.npz" --backend both --out layer7-repaired
lake env lean qwen-census/Operands.lean
```

The [model, hashes and ordered export](qwen-gather.md) are pinned. Omit
`--download` when the cache is present. `--census-only` skips generation.
`--save-sites` and `--prove-bytes` retain real operands locally. The latter
recomputes the witness from all 896 activation and weight bytes per row
in the Lean kernel. Without it, the runner regenerates and replays the
[448 pair sums](../examples/census/Intervention.lean).

### All 168 projections

The [adapter](../tools/qwen_census.py) compares every packed matrix to
the original public export. At K = 896 it needs 4 input rows, at K = 4,864
it needs 12. For the ordered probe it inverts the activation permutation
so each physical window arrives intact. A separate run uses the same
logical input as the packed path to check that the repair restores outputs.

| Compiled path | Unsafe pairs decoded | Different i32 outputs on shared inputs |
| --- | ---: | ---: |
| Ordered source using wide signed dots | 0 | 0 |
| Packed wide signed dot | 0 | 0 |
| Packed raw U8 × S8 pairs | **715** | **1,130** |
| Ordered raw pairs | 0 | 0 |
| Automatic selection, 76 ordered and 20 packed groups | 0 | 0 |

Each compiler checked 1,388,544 i32 values per stream. Of 178,913,280
physical pairs, 715 can clip across 539 of 304,128 channels and 123 of
168 projections. The largest count is 19 in one channel. Static coefficient
inspection supplies positions. The compiled decoder independently supplies
counts. The automatic route uses the selected templates' outputs.

For a cross-check against the [lean-quantization experiment](https://github.com/shencebebetterme/lean-quantization/tree/12a95a7462afb9bb1d089b37d02c654d6f86e2df/examples/census),
add `--reference /path/to/qwen.stock` to the model command. This reads
the original node order and compares complete little-endian streams and
all incident positions. In the [recorded run](../examples/census/qwen/summary.json)
wide and repaired bytes matched the two host ORT files. The explicit
saturating path matched both Haswell ORT files, the AVX2 control and
oneDNN. Both compilers reproduced `observed.bin` byte for byte. No other
checkout is needed without this flag.

### One scalar changes a token

Feed “How do you pronounce this word?” with the fixed ChatML prompt
and empty cache. Isolate the packed saturating kernel at layer 7
`o_proj` only, leaving all other projections wide. The [all-input
guard](../examples/census/qwen/refused.lean) flags one pair among 401,408
on this matrix. It also clips on the observed data.

| Measured quantity | Value |
| --- | --- |
| Token row, output channel, K lanes (zero-based) | 0, 490, 290–291 |
| Activations, weights | [155, 216], [−44, −127] |
| Raw pair → i16 → i32 | −34,252 → −32,768 |
| Zero point × weight sum | 156 × 121 |
| Corrected output | −15,152 → −13,668 |

The isolated run changes “The” (785) to “To” (1249). Independently,
[one ScatterND](../tools/pair_intervention.py) after that projection in
the complete ordered ONNX model overwrites just this i32 scalar. Supplying
the original or changed value reproduces the respective logits and all
48 present K/V buffers. Using the refused packed path throughout changes
the first token to “1” (16). The safe policy restores “The”.

On “What is the capital of France?” wide and automatic runs produce
“The capital of France is Paris.” The unsafe path first diverges at
token 6 and reads “The capital of France is the capital of” after eight
steps. Each run consumes its own greedy tokens and K/V cache.

Inspect [packed StableHLO](../examples/census/qwen/packed.mlir),
[ordered StableHLO](../examples/census/qwen/ordered.mlir),
[XLA HLO](../examples/census/qwen/xla_packed.hlo) and
[IREE Flow](../examples/census/qwen/iree_packed.flow.mlir). The
[decoder](../examples/census/qwen/decoder.mlir) has its own
[XLA](../examples/census/qwen/xla_decoder.hlo) and
[IREE](../examples/census/qwen/iree_decoder.flow.mlir) artifacts.
The explicit clamp appears in XLA HLO and as signed max/min in Flow.
These captures make no assertion about a particular CPU instruction.

The [SSA reader](../tools/narrow_ir.py), NPZ and ONNX adapters, native
execution, compiler implementations, full-model outputs and speed are
outside the proof. The diagnostic exposes a numerical risk. Its explicit
elementwise products can be expensive and provide no speedup guarantee.
