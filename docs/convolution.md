# Folding convolution layouts

An image model receives NCHW activations and OIHW filters. A frontend
transposes both into NHWC and HWIO, calls `stablehlo.convolution`, then
converts the result back to NCHW. A compiler can express these layouts
directly in the operation's dimension numbers. A mistake in either direction
can silently exchange a channel and a spatial axis with the same extent.

[Run the pass](../tools/fold_conv.py) after `lake build` and installing
[the pinned MLIR environment](../requirements-mlir.txt).

```sh
demo=$(mktemp -d)
src=examples/mlir/conv_stem.mlir
python tools/fold_conv.py "$src" > "$demo/folded.mlir"
python tools/fold_conv.py "$src" --candidate "$demo/folded.mlir" \
    --emit-lean > "$demo/Stem.lean"
lake env lean -DwarningAsError=true "$demo/Stem.lean"
python tools/replay_conv.py
python tests/test_conv.py
```

| Example | What is checked |
| --- | --- |
| [Image stem](../examples/mlir/conv_stem.mlir) | Three transposes disappear. [Lean](../StableHLO/ConvStem.lean) checks all 118,013,952 ordered operand pairs, including padding. JAX CPU evaluates both serialized graphs on one deterministic integer-valued f32 input and filter. Both match an independent int64 calculation at all 802,816 outputs. |
| [Asymmetric window](../tools/replay_conv.py) | Stride `[2,1]`, kernel dilation `[1,2]` and padding `[[1,1],[2,1]]`. JAX CPU and the StableHLO interpreter agree with int64 at all 72 outputs on both sides. Switching the low and high width padding preserves the shape but changes values. |
| [Pointwise convolution](../examples/mlir/conv_point.mlir) | The NCHW and NHWC shapes both equal `[1,2,2,2]`. A [wrong channel axis](../examples/mlir/conv_wrong.mlir) passes type checking. The original and correct programs give 1 at the origin. The wrong one gives 0, both in [Lean](../StableHLO/ConvExample.lean) and on the two execution engines. |

The first example uses a `1×3×224×224` image, 64 filters of shape `3×7×7`,
stride 2 and padding 3. Its output has `1×64×112×112` entries. Each receives
`7×7×3` ordered pairs. The counts describe the logical operation. The
backend may already fuse transposes or choose a different physical layout.
No allocation, latency or throughput saving is assumed.

The same image stem also tests an output-axis error. Both spatial extents
are 112. Swapping them in the folded dimension numbers still passes the
MLIR verifier. Lean rejects this pair. On the synthetic input and filters
from `np.random.default_rng(930)`, JAX CPU returns **40 instead of 30** at
`[0,0,0,1]`. Exactly **790,906 of 802,816** entries differ from the intended
result. The test independently checks the entire wrong output against
the transposed integer oracle. This count describes one deterministic
input and filter pair. It cannot predict how often a deployed model fails.

## A candidate supplied by another compiler

```sh
python tools/fold_conv.py examples/mlir/conv_point.mlir \
    --candidate examples/mlir/conv_wrong.mlir
```

Exit 0 prints the candidate or, with `--emit-lean`, the corresponding Lean
source. Exit 1 means the Lean predicate rejected the pair. Exit 2 reports
an unsupported profile, a parse error or a replay failure. On failure stdout
is empty. The JSON report goes to stderr. A failed sufficient test alone
does not show an observable difference. The pointwise example supplies
an independent witness. Set only `x[0,1,0,0]` and `w[0,1,0,0]` to one.

## Why the check works

The model follows [StableHLO 1.13.5 convolution](https://github.com/openxla/stablehlo/blob/v1.13.5/docs/spec.md#convolution)
for a single static, dense, unquantized rank-four operation in `@main`.
The two operands and the result can have independent transpose chains.
Dimensions are positive. All tensors share one of `f16`, `bf16`, `f32` or `i32`.
The profile requires default precision, positive strides and kernel dilation,
unit input dilation, nonnegative padding, no reversal, and unit batch and
feature group counts. Other operators or unrecognized attributes are rejected.

1. [Window arithmetic](../StableHLO/Convolution.lean) derives the output
   extent and proves that `output * stride + tap * dilation` is in the
   padded interval. An input is absent exactly when this address falls on
   a padded edge. In the StableHLO instance an absent input contributes zero.
2. [Import](../StableHLO/ConvImport.lean) validates the three permutations
   against the logical shapes `[N,H,W,C]`, `[KH,KW,C,F]` and `[N,OH,OW,F]`.
   The output path uses the inverse permutation. The checker verifies the
   window parameters on both sides, the claimed number of terms and the
   three symbolic paths with a scan budget of zero.
3. `Conv.Request.preserves_of_accepts` gives equality of the ordered pairs
   for every logical output and every kernel coordinate, for arbitrary
   inputs and filters. It also gives equality of physical outputs with any
   common evaluator. This permits order-sensitive arithmetic. The theorem
   makes no assumption that floating addition is associative.
4. The Python adapter reparses the two serialized modules, extracts both
   programs and replays the theorem with `decide +kernel` before publishing
   a candidate. `tools/replay_conv.py` compares the generated image-stem
   request and proof with the checked-in version. `scripts/replay.py`
   independently checks that theorem with Nanoda.

MLIR parsing, extraction, physical memory behavior and the backends remain
outside the theorem. Two hardware kernels may use different evaluators,
rounding or reduction orders. The numerical comparisons use small integer
data chosen so all partial sums in the tested examples are exactly
representable.

## Differential coverage

[The tests](../tests/test_conv.py) exercise 24 triples of permutations.
Every permutation of four axes occurs once in each of the input, filter
and output positions. Each triple goes through Lean, JAX CPU on both
modules and an independent int64 oracle. Only the canonical folded
module is run through the interpreter in this sweep. With the pinned
`jaxlib==0.8.2`, interpreting one original noncanonical layout terminated
the process during index flattening. Its JAX CPU result agreed with the
oracle. The scope of this observation is the tested interpreter build.

Further CPU cases cover all four supported element types with two
transposes on each path, and a result-only transpose. The tests also
check rejection of grouped or reversed windows, changed padding, unsupported
metadata, an incorrect term count and simulated proof replay failure.
