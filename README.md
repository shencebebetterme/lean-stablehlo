# Lean StableHLO

Check StableHLO rewrites and deployment shapes against exported constraints. A failed check can pinpoint a shape or a source coordinate.

[简体中文](README.zh-CN.md) · [How the proofs work](docs/model.md) · [CLI and CI](docs/validator.md) · [Hexagon paper](https://hexagonmath.org/2612.12393v1) · [BibTeX](#citation) · [LeanFactory](https://github.com/shencebebetterme/LeanFactory)

> **All 26 output values matched on XLA CPU. Eighteen came from different input coordinates.**

Before dropping a negative-index adjustment from a transposed JAX cache update, compare the origins of its outputs. This [deliberately faulty deployment](examples/window/omitted.json) skips the write-row adjustment and passes at both ends of `[-4, 0]`. Giving each input element a unique ID exposes the error inside the interval.

## Can equal cache values hide a bad dynamic write?

Verify the [original policy](examples/window/wrapped.json) and the counterexample offline from the repository root. Use the [pinned Lean toolchain](lean-toolchain) and Python 3.10+ with the standard library alone.

```sh
lake build StableHLO.Window
p=examples/window
python3 -S tools/check_window.py "$p/wrapped.json" \
  --verify "$p/wrapped.lean"

# Counterexample, expected exit 1
python3 -S tools/check_window.py "$p/omitted.json" \
  --verify "$p/omitted.lean"
```

The [checker](tools/check_window.py) returns 0 for the first record. The second returns 1 with `negative_start`, zero `word_mismatches` and 18 `origin_mismatches`. For write start `[-1, 7]`, twelve cache cells and all six cells in the read window change origin.

| [Counterexample](examples/window/omitted.lean) | Source | Deployment |
|---|---|---|
| Effective write start | `[1, 2]` | `[0, 2]` |
| Value at cache `[0, 2]` | 11 | 11 |
| Origin of that value | Original cache `[0, 2]`, ID 2 | Patch `[0, 0]`, ID 20 |

[Lean](StableHLO/Window.lean) checks both observations and uses this cell to refute the claim that the rewrite preserves every admitted start and payload. Exit 1 with `observation_mismatch` establishes only that a record disagrees with its own model. Input, certificate or tool errors return 2.

### Which sign test should stay?

The [CPU sweep](tests/window_differential.py) found wrong origins for 2,592 of 4,320 start tuples. Repeated input values hid 1,944 of those failures. Moving one test from the write column to the write row made all 4,320 cases pass.

[Lean proves](StableHLO/Window.lean) exactly which of four sign tests are necessary for arbitrary payloads in this fixed rank-two i32 graph family. Applying the proof requires accurate captures, exact template matching and enforcement of the signed intervals.

To recompile and verify this fix, use Python 3.13 with the [JAX CPU dependencies](requirements-mlir.txt).

```sh
p=examples/window
out=$(mktemp -d)
python3 tools/capture_window.py --specialize "$p/omitted.json" --out "$out"
python3 -S tools/check_window.py "$out/specialized.json" --verify "$out/specialized.lean"
```

[Proof and recapture](docs/window.md) · [Verified refusal](examples/window/omitted.lean) · [Removing all four tests](examples/window/saturated.lean)

## Other rewrites and shape checks

This Lean 4 project checks static StableHLO rewrites and dynamic shape profiles, produces
coordinates for failures and emits Lean source certificates that the kernel
can replay. It accepts JAX-exported MLIR pairs or JSON requests. Given one module,
it can also propose a checked dot or convolution layout change, broadcast
fusion, integer projection packing, activation Gather elimination, shard
reduction or grouped-query attention rewrite.

For a deployment profile, the shape checker tests whether every admitted shape satisfies the export guards. It returns a concrete failing shape or proves that the modeled layouts read the same input elements.

[Replay a proof](https://github.com/shencebebetterme/LeanFactory/blob/main/PROJECTS.md#lean-stablehlo)

## Does every deployed shape pass the export guards?

A [JAX export](examples/profile/export.mlir) reshapes `[b, 4*k]`, adds a
broadcast bias and slices the first two blocks. The endpoints 8 and 20
both pass. A dense range between them admits **[1, 9]**, which fails.
[Lean proves](StableHLO/Profile.lean) three probes decide the entire
arithmetic grid. It checks signed guards, inferred output shape and
agreement of two independent indexing formulas for every output coordinate.

```sh
lake build
p=examples/profile
python3 tools/check_profile.py --verify-lean "$p/aligned.lean" "$p/aligned.json"
python3 tools/check_profile.py --verify-lean "$p/dense.lean" "$p/dense.json"  # exit 1
# With requirements-mlir.txt installed
python3 tools/check_profile.py --mlir "$p/export.mlir" --verify-lean "$p/aligned-mlir.lean" "$p/aligned.json"
```

`--verify-lean` compares deterministic certificate bytes, including raw
input digests, and runs only the regenerated proof. A mismatch exits 2.
JSON alone trusts the supplied source. With `--mlir`, the reader traces
the actual assertion operands and checks the full JAX template. The
[CPU differential test](tests/profile_differential.py) covers 118 shapes
across three exports and refuses 14 mutated graphs. Deployment must enforce
the grid and layout. General graph semantics and backend numerics remain
outside the proof.

[Contract, limits and replay](docs/profile.md) · [Positive proof](examples/profile/aligned-mlir.lean) · [Counterexample](examples/profile/dense-mlir.lean)

## Rewrite an exported JAX attention graph

The [attention tool](tools/rewrite_attention.py) accepts StableHLO text,
MLIR bytecode and the portable module inside a JAX export. It checks the
serialized candidate, replays Lean proofs for the changed regions and can
compile and compare both programs on **XLA and IREE CPU**. The demo includes
the mask, softmax and both products. Use Python 3.13 and a fresh output path.

```sh
lake build
python -m pip install --only-binary=:all: -r requirements-iree.txt
python tools/replay_attention.py --backend both --out attention-run
python tools/rewrite_attention.py attention-run/portable/source.stablehlo \
  --inputs attention-run/inputs.npz --backend both --out attention-optimized
lake env lean attention-optimized/certificate.lean
```

The default rewrite transposes **2** key heads before expanding to **14**.
Across 192 attention calls in Qwen2.5 it preserved all 709,632 observed
f32 outputs on each backend. An optional grouping changes how dots are
batched. Lean proves that the input pairs agree. XLA changed 459,531
outputs and IREE changed none, each relative to its own source graph.
On a separate prompt XLA's first word changed from “As” to “I”.

Even the default layout rule can change downstream floating-point
behavior after compilation. A [small counterexample](docs/attention.md#an-exact-layout-rewrite-can-still-change-a-compiled-decision)
switches the largest output component from 0 to 1 on XLA. With test
inputs the tool blocks publication on any bit difference by default.

[Use your own module](docs/attention.md) · [Read the certificate](examples/attention/hoist.lean) · [Inspect the paired graphs](examples/attention/) · [Qwen measurements](examples/attention/qwen.json)

## When does freezing a scale change the quantized byte?

For **91 / 14**, XLA multiplied by the rounded reciprocal after the scale
became constant. Rounding to nearest even changed the output from 6 to 7.
Among 32,512 inputs, XLA changed 7,886 f32 results and **four i8 codes**.
The StableHLO interpreter, IREE and both dynamic-scale runs retained direct
division. The [CPU experiment](docs/divmul.md) also compares an integer
Div/Mul pattern on 65,280 pairs per width and proves a safe select rewrite.

On [Qwen2.5 BF16 weights](docs/weights.md) the same XLA transformation
changed **102 of 357,826,560** signed bytes. Replacing just one coefficient
in layer 0 changed the first word from “The” to “To”. Applying the
[proved i32 correction](examples/reciprocal/Byte.lean) to the original dot
independently reproduced every logit and all 48 cache tensors.

## One clipped pair can change a generated word

On Qwen2.5, layer 7's output projection has **one risky pair in
401,408**. On “How do you pronounce this word?” it changed one i32 value
from −15,152 to −13,668. The first token switched from “The” to “To”
on both CPU compilers. Replacing only that scalar in the complete ONNX
graph reproduced every logit and all 48 cache tensors.

The [pair lowering tool](tools/lower_pairs.py) can refuse elimination
or keep the original Gather automatically. A compiled decoder found
**715** risky pairs across 168 projections without any calibration data.
The repair recovered all **1,388,544** measured i32 outputs. These graphs
explicitly model saturation. Ordinary wide dots matched the reference.

[Run without weights](docs/census.md) · [Qwen results](examples/census/qwen/summary.json) · [Replay the changed scalar](examples/census/Intervention.lean) · [Compiled IR](examples/census/qwen/)

## Can 96 activation Gathers move into the weights?

On **Qwen2.5-0.5B-Instruct INT8**, XLA and IREE each ran the ordered
and packed projections in all 24 layers. Packing reduces **168 dots
to 96** and precomputes 304,128 weight sums. Each of the four runs
matched the reference on **10,036,224** integer values and **4,624**
boundary tensors across eight greedy steps.

The [compiler gate](docs/gather.md) checks the emitted StableHLO and
every packed byte. With the same graph and stale weights on one prefill
call, both compilers changed the first word from “The” to “France”.
An optional Lean check also finds **715** packed pairs that could clip
under raw u8 × i8 signed-word accumulation. Centering the bytes at 128
leaves zero such pairs. This distinction matters when choosing a CPU
lowering.

[Reproduce with Qwen](docs/qwen-gather.md) · [Run without weights](docs/gather.md#try-the-compiler-gate-without-a-model) · [XLA HLO and IREE Flow](examples/gather/qwen/) · [Measurements](examples/gather/qwen/summary.json)

## Can one rounding step change the next token?

On **Qwen2.5-0.5B-Instruct INT8**, a checked incremental KV cache matched
the original graph in **3,888 boundary checks** over eight greedy steps.
A shape-correct head ordering error changed the first token from 785 to 99572.

A second prompt exposed a numerical limit of a valid index rewrite. XLA
removed the key broadcast and changed the predicted first word from
“The” to “To”. In a separate test we changed just **one** score in the
original ONNX graph, keeping every other operation in place.

| One score at layer 2, head 7 | Output projection scale | Next token |
| --- | --- | --- |
| Original `0x42298a62` | `0x3c7ad808` | The |
| **Nearest to the exact dot** `0x42298a63` | **`0x3c7ad809`** | **I** |
| Grouped kernel's value `0x42298a64` | `0x3c7ad808` | The |

Lean proves the nearest value from 64 pairs of binary32 inputs. The scale
and token changes are CPU observations. Replay the score offline with
`python tools/replay_gqa.py` after `lake build` and the [MLIR dependencies](requirements-mlir.txt).

[Run Qwen and inspect the controls](docs/qwen.md) · [Observed results](examples/gqa/qwen.json) · [Score proof](examples/gqa/score.lean) · [Optimized CPU HLO](examples/gqa/cpu/prefill_grouped.hlo)

## Would packing three projections change the predicted intent?

We replaced the 18 integer Q/K/V nodes of the released quantized
**all-MiniLM-L6-v2** encoder. Seven ONNX Runtime segments exchange real
activations with six JAX → StableHLO → XLA CPU projection calls. A
well-typed query/key swap serves as a negative control.

| BANKING77, 3,080 held-out queries | ONNX | XLA, three dots | XLA, one checked dot | Q/K swapped |
| --- | ---: | ---: | ---: | ---: |
| Changed integer projection values | 0 | 0 | **0** | 1,290,088,168 |
| Changed intent predictions | 0 | 0 | **0** | 2,628 |
| Correct predictions using fixed training centroids | 2,606 | 2,606 | **2,606** | 437 |

All **1,366,032,384** integer results and the final hidden-state bytes
matched the original graph in both correct runs. Lean proves the integer
rewrite and its composition under explicit assumptions. The end-to-end
results are measurements. With constant weights XLA produced one wider
dot per layer and eliminated runtime concatenation.

[Reproduce the model experiment](docs/minilm.md) · [Inspect the report](examples/minilm/banking77.json) · [Check the proof](examples/minilm/fused.lean) · [Replay the counterexample](examples/minilm/swapped.lean)

[Pack signed-byte Q/K/V projections](docs/qkv.md) and check the exact
slice offsets. A query/key swap has a Lean counterexample that both the
StableHLO interpreter and XLA CPU reproduce.

## Verify Q Kᵀ in four commands

![A single nonzero key at row 1, depth 0 distinguishes axis 3 from axis 2. A type-correct fold can read row 0, depth 1 and return 0 instead of 1.](docs/attention-axis.svg)

With [Elan](https://github.com/leanprover/elan) installed, run the following.

```sh
lake build
.lake/build/bin/shlo-check --limit 0 examples/qkt.json
.lake/build/bin/shlo-check --emit-lean examples/qkt.json > /tmp/QKT.lean
lake env lean /tmp/QKT.lean
```

| [Before](examples/mlir/qkt_before.mlir) | [After](examples/mlir/qkt_after.mlir) |
| --- | --- |
| Transpose K from `[B,H,N,D]` to `[B,H,D,N]` | Use K directly |
| `dot_general` contracts Q axis 3 with transposed K axis 2 | Contract Q axis 3 with K axis 3 |

Both graphs read `Q[b,h,m,d]` and `K[b,h,n,d]` for every output
`[b,h,m,n]` and depth `d`. The checker returns `same_inputs` for
**17,179,869,184 ordered operand pairs** with scanning disabled. This count
is the product of the output shape `[2,16,2048,4096]` and depth 64. No tensor
of that size is allocated or executed.

The [theorem](StableHLO/DotImport.lean) holds for any common evaluator of
those ordered pairs. Floating-point bit identity requires the same numerical
behavior, including the accumulation schedule. A backend can choose a
different schedule. The example removes one IR operation. Hardware speedups
and memory savings would require separate measurements.

## Reproduce a silent error

If the key count happens to equal the depth, deleting the transpose while
keeping RHS axis 2 can still produce a well-typed model. Try the
[same-shape failure](examples/qkt-wrong.json).

```sh
.lake/build/bin/shlo-check examples/qkt-wrong.json   # expected exit 1
```

At canonical RHS coordinate `[0,0,1,0]`, the two paths read K at
`[0,0,1,0]` and `[0,0,0,1]`. The certificate establishes a difference in
the operand. The [replay script](tools/replay_qkt.py) goes further for this
example. A unit query and key distinguish the final numerical outputs in
both JAX CPU and the StableHLO reference interpreter.

| Output at `[0,0,0,1]` | Original | Correct rewrite | Wrong rewrite |
| --- | ---: | ---: | ---: |
| Small f32 example | 1 | 1 | 0 |

The same script tests all 16 positions in a 4 × 4 key matrix. A one-hot query selects the depth of the single nonzero key entry. All 4 diagonal tests would miss the bad rewrite. All 12 off-diagonal tests expose it. Each comparison checks the full output against NumPy, JAX CPU and the reference interpreter.

## Check JAX StableHLO directly

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-mlir.txt
python tools/check_mlir.py examples/mlir/qkt_before.mlir examples/mlir/qkt_after.mlir
python tools/replay_qkt.py
scripts/check.sh --all
```

The [reader](tools/check_mlir.py) runs the MLIR parser and verifier, follows
SSA operands and rejects unsupported graphs. `--dump-json` shows what is
passed to Lean. `--emit-lean` emits a certificate for the extracted
attributes. Parsing, attribute extraction, the compiler and device kernels
remain outside the proof.

## Generate a checked optimization

The [prototype pass](tools/fold_transpose.py) removes a transpose immediately
before a dot, remaps batching and contracting axes using the MLIR API and
checks the proposed graph. It prints optimized MLIR only after the validator
accepts **and** Lean replays the generated theorem.

```sh
python tools/fold_transpose.py examples/mlir/qkt_before.mlir > /tmp/qkt_folded.mlir
python tools/fold_transpose.py --emit-lean examples/mlir/qkt_before.mlir > /tmp/QKT_fusion.lean
python tools/fold_transpose.py examples/mlir/swap_free_axes.mlir  # expected exit 1
```

The last candidate passes MLIR verification. Its two equal-sized free axes
would silently trade places, so Lean produces an operand mismatch and the
pass emits no transformed graph. See the [pass contract](docs/validator.md#generating-a-candidate).

## Fuse a broadcast and transpose in one JAX module

Give [the fusion tool](tools/fuse_broadcast.py) one original module. It
derives a candidate, verifies the MLIR, extracts both paths from the text
and replays a positive certificate before publishing the optimized module. Use the
Python environment above and fresh output paths.

```sh
demo=$(mktemp -d)
python tools/fuse_broadcast.py examples/mlir/mask_before.mlir > "$demo/mask.mlir"
python tools/fuse_broadcast.py --emit-lean examples/mlir/mask_before.mlir > "$demo/Mask.lean"
lake env lean "$demo/Mask.lean"
python tools/fuse_broadcast.py examples/mlir/shared_key.mlir > "$demo/shared-key.mlir"
python tools/replay_mask.py
```

| Original JAX function | Generated broadcast | Symbolic check with zero scan budget |
| --- | --- | --- |
| [Attention mask](examples/mlir/mask_before.mlir) | `[query,key]` into `[batch,query,head,key]` on axes `[1,3]` | 2,147,483,648 result positions |
| [Keys shared by heads](examples/mlir/shared_key.mlir) | `[batch,key,depth]` into `[batch,head,depth,key]` on axes `[0,3,2]` | 17,179,869,184 ordered pairs at the dot |

The tool composes whole runs containing a broadcast, including transposes
on either side. A reshape separates runs. Both operands of a terminal dot
can be optimized independently. The [fusion theorem](StableHLO/Fusion.lean)
justifies replacing a run in a larger path. The certificate checks the
**actual proposed pair** in the model. MLIR extraction and execution remain
outside Lean.

The [small replay](tools/replay_mask.py) feeds the emitted MLIR itself to
the JAX CPU compiler and the StableHLO interpreter. Both agree with NumPy
on all **1,920** positions from a rectangular 3 × 5 mask and all **120**
scores from a shared-key dot. It also demonstrates why a transpose needs
its inverse. On the [three-cycle](examples/mlir/broadcast_cycle.mlir), both
`[2,0]` and `[1,2]` type-check. With a pulse at `[1,0]`, output `[0,0,1]`
is 1 for the original and the approved rewrite, and 0 for the rejected one.
See the [pass contract](docs/validator.md#broadcast-fusion).

## Split column reductions across calibration shards

[The reduction pass](tools/split_reduce.py) turns a leading-axis
`concatenate → convert → reduce` into local reductions and a pointwise
merge tree. Four `[4194304,128]` signed-byte batches feed one column sum.
The original graph has **2,147,483,648** elements in the concatenation.
The replacement passes **512** i32 partial sums into the merge. These are
logical value counts from an abstract JAX lowering. Device memory and
communication savings depend on the backend.

```sh
demo=$(mktemp -d)
src=examples/mlir/reduce_calibration.mlir
python tools/split_reduce.py "$src" > "$demo/parts.mlir"
python tools/split_reduce.py "$src" --candidate examples/mlir/reduce_local_calibration.mlir \
    --emit-lean > "$demo/Calibration.lean"
lake env lean "$demo/Calibration.lean"
python tools/replay_reduce.py --all
```

The [certificate](examples/Calibration.lean) covers every legal reduction
tree and all input values. Associativity and a two-sided unit suffice in
shard order. Permuting shards would require a separate argument such as
commutativity. The widened sum is safe at every node through **2²⁴ rows**.
One additional −128 can underflow i32. The pass also supports i32 maximum
and minimum, and Boolean any and all.

For f32 inputs `[33554432, 1, −33554432, 1]`, both the reference interpreter
and JAX CPU produced **1 before and 0 after** on the tested setup.
Floating addition lacks associativity, so the tool refuses it. See
[the exact scope, numerical limits and replay](docs/reductions.md).

## Remove three transposes from a vision model

The [image stem](examples/mlir/conv_stem.mlir) accepts a 224 × 224 RGB
image in NCHW order. It converts the image and filters into NHWC and HWIO,
then converts the output back. [The pass](tools/fold_conv.py) folds the
three transposes into the convolution dimension numbers. The
[checked certificate](StableHLO/ConvStem.lean) preserves **118,013,952**
ordered pairs, including padding. Both serialized graphs agree with an
independent int64 calculation at **802,816** output positions on the test
input. An intentional swap of the two 112-wide output axes also passes
type checking. Lean rejects it. The same synthetic sample changes at
**790,906 positions**, including `[0,0,0,1]` where 30 becomes 40.

```sh
demo=$(mktemp -d)
src=examples/mlir/conv_stem.mlir
python tools/fold_conv.py "$src" > "$demo/folded.mlir"
python tools/fold_conv.py "$src" --candidate "$demo/folded.mlir" --emit-lean > "$demo/Stem.lean"
lake env lean "$demo/Stem.lean"
python tools/replay_conv.py
```

If the width, height and channel count are all two, a wrong channel axis
can pass type checking. Lean, JAX CPU and the StableHLO interpreter all
give **1 → 0** at the origin on [a one-hot example](StableHLO/ConvExample.lean).
See [how to check an external candidate](docs/convolution.md) for the exact
scope and interpreter limitations.

## More examples

| Input to `.lake/build/bin/shlo-check` | Expected result |
| --- | --- |
| [attention.json](examples/attention.json) | Fuse a broadcast and transpose into one broadcast over 2,147,483,648 result positions |
| [cycle.json](examples/cycle.json) | Show why repeating transpose `[1,2,0]` twice changes a 2 × 2 × 2 cube |
| [mixed.json](examples/mixed.json) | Verify a transpose followed by a reshape by checking six row-major positions |
| [mixed.json](examples/mixed.json) with `--limit 5` | Return `unknown` instead of accepting a matching prefix |

Use exit code **0** to accept, **1** to inspect a mismatch, **2** for invalid
or unsupported input and **3** for an inconclusive scan. The dot check
preserves both ordered operands. A mismatch there need not imply a different
numerical answer.

## What CI checks

- `scripts/check.sh` builds with Lean 4.35.0, audits theorem dependencies,
  replays the library through `leanchecker`, tests the CLI and rechecks
  emitted certificates using `decide +kernel`. No external Lean packages.
- `python3 scripts/replay.py` rechecks public library theorem roots and
  dependencies together with the four-shard certificate using Nanoda.
  Independent exports cover three dynamic windows, two MiniLM, seven GQA, five attention,
  seven Gather and seven census certificates, including numerical and deployment counterexamples.
- `scripts/check.sh --all` adds [192 layout pairs](tests/differential.py),
  including 50 counterexamples replayed on one-hot inputs, and
  [24 multi-axis dot pairs](tests/dot_differential.py) in
  [StableHLO's reference interpreter](https://openxla.org/stablehlo/reference).
  It also checks [36 five-operation fusion paths](tests/test_fuse.py)
  and [30 reduction pairs](tools/replay_reduce.py). It checks
  [24 convolution layout triples](tests/test_conv.py) on JAX CPU and
  compares both sides with independent integer results. It also runs the
  [QKV packing gate](tests/test_qkv.py), [GQA checks](tests/test_gqa.py)
  and their interpreter and XLA replays, plus [attention validation](tests/test_attention.py),
  [Gather program and data checks](tests/test_gather.py) and
  [all 65,536 signed weight pairs](tests/test_census.py) through XLA.
- With [IREE dependencies](requirements-iree.txt), CI compiles all three
  attention formats, Gather examples and the pair census on XLA and IREE CPU.
- With [model dependencies](requirements-minilm.txt), `python3 tests/test_minilm.py`
  and `python3 tests/test_qwen.py` check local two-block graphs.
  `python3 tests/test_qwen_gather.py` adds four projection families and
  rechecks the real parameter-free modules without downloading weights. The manual workflow offers `banking77` and `qwen`
  for the pinned public models.

The handwritten semantics target [StableHLO 1.13.5](https://github.com/openxla/stablehlo/blob/v1.13.5/docs/spec.md).
The supported static fragments include `reshape`, `transpose`,
`broadcast_in_dim`, the ordered operand paths of a terminal `dot_general`,
leading-axis `concatenate` and `reduce` with selected exact operations,
integer projection packing with unit-stride `slice`, bijective last-axis
`gather`, saturating adjacent products and their signed-remainder decoder,
cache updates via
`dynamic_update_slice` followed by `dynamic_slice`, grouped attention operands and dense 2-D
`convolution` with a common evaluator. The projection model uses ordinary
integer tensors. StableHLO quantized element types are outside its scope. This project is
independent of OpenXLA.

## Citation

Ce Shen. [A Complete Binary Test for Window Rewrites in lean-stablehlo](https://hexagonmath.org/2612.12393v1). Hexagon, 2026.

[PDF](https://hexagonmath.org/pdf/2612.12393v1) · [Download BibTeX](https://hexagonmath.org/api/bibtex/2612.12393v1)

```bibtex
@misc{hexagon:2612.12393v1,
  title={{A Complete Binary Test for Window Rewrites in lean-stablehlo}},
  author={{Ce Shen}},
  key={hexagon:2612.12393v1},
  howpublished={Hexagon preprint hexagon:2612.12393v1},
  year={2026},
  note={Contributor credit: Ce Shen. Text origin: Primarily AI-generated.
        All parts of this contribution have been checked and understood by a human.
        Declared AI tools: OpenAI generative AI tool (AI)},
  url={https://hexagonmath.org/2612.12393v1}
}
```
