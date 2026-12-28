# From an index equation to a rewrite certificate

The model follows [StableHLO 1.13.5](https://github.com/openxla/stablehlo/blob/v1.13.5/docs/spec.md).
That is also the version exposed by the pinned JAX wheel. The project
formalizes a small fragment by hand. The mapping from the published prose
to the Lean definitions is a review obligation.

## Shapes and ranks

A shape `s` is a list of natural numbers. The type `Index s` assigns every
axis `d : Fin s.length` a coordinate strictly below `s[d]`. A tensor is a
function from these indices to arbitrary values. This keeps scalar and
zero-sized tensors distinct.

- `[]` has the empty tuple as its sole index, at position zero.
- `[2,0,3]` has no indices. Any two tensors at this shape are extensionally
  equal, including when an intermediate dimension would be a zero divisor.

[StableHLO reshape](https://github.com/openxla/stablehlo/blob/v1.13.5/docs/spec.md#reshape)
uses matching positions in lexicographic order. The encoder in
[Index.lean](../StableHLO/Index.lean) takes the first coordinate times the
product of all remaining extents, then adds the recursively encoded tail.
Decoding uses quotient and remainder. A live flat index proves the divisor
positive. `Index.encode_decode` and `Index.decode_encode` give both inverse
laws. The separate theorem `Index.encode_lt_iff_lex` identifies the order
against a recursive first-differing-axis comparison. These facts justify
representing reshape by the identity on row-major positions.
`reshape_reshape` composes any two equal-element-count shape changes.

## Which way does the permutation go?

[Transpose](https://github.com/openxla/stablehlo/blob/v1.13.5/docs/spec.md#transpose)
stores the input axis for each output axis.
[Broadcast](https://github.com/openxla/stablehlo/blob/v1.13.5/docs/spec.md#broadcast_in_dim)
stores an output axis for each input axis. To compose them, the model turns
a transpose into a broadcast with its **inverse** permutation. The permutation
record includes both inverse laws and shape agreement.
`Permutation.pull_perm` proves the output-to-input equation from the spec.
`Broadcast.pull_val` specifies how an input singleton always reads zero.

| Rewrite | Theorem in [Axes.lean](../StableHLO/Axes.lean) |
| --- | --- |
| Compose arbitrary permutations | `transpose_transpose` |
| Remove a permutation followed by its inverse | `transpose_inverse` |
| Fuse two broadcasts | `broadcast_broadcast` |
| Push a transpose into the broadcast dimensions | `transpose_broadcast` |
| Push a transpose of the operand into a broadcast | `broadcast_transpose` |

For the mask example, broadcasting on axes `[2,3]` and transposing by
`[0,2,1,3]` reads `mask[query,key]` at `[batch,query,head,key]`. The fused
broadcast therefore uses `[1,3]`. The result never depends on batch or head.

## Fusing a run inside a larger path

[Fusion.lean](../StableHLO/Fusion.lean) follows each source axis forward
through the program. Write `a` for the map so far. For a broadcast with
dimensions `b`, update it to `i ↦ b[a[i]]`. For a transpose with permutation
`p`, update it to `i ↦ inverse(p)[a[i]]`. The maps stay injective, and a
non-singleton source dimension still has the same extent at its destination.
The resulting list may be unsorted. This is legal under
[StableHLO broadcast_in_dim C2–C5](https://github.com/openxla/stablehlo/blob/v1.13.5/docs/spec.md#broadcast_in_dim).

- `Path.composeAxes_iff` shows that composition succeeds exactly on paths
  containing only axis operations. `Path.composeAxes_append` lets a pass
  process the run from left to right or combine separately compiled pieces.
- `Path.fuse_in_context` proves equality after replacing any such run with
  its single broadcast, for every preceding and following layout path.
  `Path.fuse_shorter` proves a strict decrease in the number of steps if
  the run had at least two operations.
- `Path.fusion_iff` characterizes **all** valid broadcasts for the isolated
  run. On a nonempty output they must place every non-singleton input axis
  in the same destination. With empty output every well-formed alternative
  is equivalent. Testing the universal property on Boolean tensors suffices.

For example, the [three-cycle](../examples/mlir/broadcast_cycle.mlir)
broadcasts on axes `[0,1]`, then uses transpose permutation `[1,2,0]`.
Its inverse is `[2,0,1]`, so the final list must be `[2,0]`. All extents
are two. A superficially plausible `[1,2]` passes the type checker but
selects input `[0,1]` where the original reads `[1,0]` at output `[0,0,1]`.
The [Lean examples](../tests/Examples.lean) certify both outcomes.

The Python pass implements the same composition rule independently.
Validation compares the entire extracted pair, including the pieces around
the run, using the decision procedure below.

## How the decision procedure works

1. [Import.lean](../StableHLO/Import.lean) checks the supplied extents,
   shape equations, finite axis bounds, uniqueness and permutation inverses.
   Successful lowering produces a shape-indexed path.
2. [Path.lean](../StableHLO/Path.lean) fuses adjacent reshapes or axis maps
   and drops identities. `Path.normalize_sound` proves equality for every
   input. Identical normalized paths can be accepted immediately.
3. [Witness.lean](../StableHLO/Witness.lean) compares two pure axis maps
   exactly. With nonempty output, a disagreement on a nonsingleton source
   axis can be exposed by setting one output coordinate to one and all
   others to zero. Singleton source axes can safely be ignored.
   `Broadcast.witness_none_iff` proves completeness for these maps.
4. [Check.lean](../StableHLO/Check.lean) scans any remaining case up to a
   user limit. `Path.check_valid` gives a postcondition for all three
   outcomes. `Path.check_complete_within_limit` excludes an inconclusive
   answer when the scan fits in the budget.

[Guarantees.lean](../StableHLO/Guarantees.lean) proves that normalization
never increases instruction count. A path of transposes and broadcasts
normalizes to at most one instruction. `Path.check_axes_limit_irrelevant`
and `Path.check_axes_complete` establish a decisive result independent of
the scan budget for this class.

A failed equality provides an output where the paths read different
addresses. Giving the first address value one and all others zero separates
the two programs. `Path.reindex_iff_bool` shows why Boolean tensors suffice
to detect any such difference. `Path.check_distinguishes` lifts a witness
to any pair of distinct values. [Certificate.lean](../StableHLO/Certificate.lean)
connects the result back to the raw list of operations and proves that
lowering succeeded. Theorems produced by `--emit-lean` evaluate this check
inside the Lean kernel from literal shapes and attributes.

## Ordered inputs to a contraction

[StableHLO dot_general](https://github.com/openxla/stablehlo/blob/v1.13.5/docs/spec.md#dot_general)
defines its operand transformations using batch, free, and contracting
axis blocks. [DotImport.lean](../StableHLO/DotImport.lean) extracts each
canonical permutation from raw dimension numbers. Batch and contracting
axes retain their supplied order. Free axes retain their order in the original
operand. Validating the full permutation also checks disjointness.

Let the four blocks of extents be B, L, R and C. The two canonical operand
shapes are B ++ L ++ C and B ++ R ++ C. The output shape is B ++ L ++ R.
The checker requires all four blocks to agree between programs. This
conservative condition can reject other valid rewrites.

For output `(b,l,r)` and contracting index `k`, the multiplication sees
`(lhs[b,l,k], rhs[b,r,k])`. [Dot.lean](../StableHLO/Dot.lean) proves this
coordinate equation in `Dot.argument_at`. `Dot.absorb_rhs_transpose`
composes an explicit transpose with the implicit canonical permutation.
`Dot.Request.same_of_result` proves equality of all ordered pairs and of
the output under any common evaluator. In particular the proof uses no
associativity, commutativity or no-overflow assumption.

The [reduction schedule](https://github.com/openxla/stablehlo/blob/v1.13.5/docs/spec.md#reduce)
can be implementation-defined. The theorem quantifies over a common
function of the output index and the whole indexed family of input pairs.
Different accumulation trees, precision rules or backend behavior need
separate justification. The importer requires matching precision_config
attributes and rejects explicit dot algorithms. This is an additional
guard at the MLIR boundary. The Lean request contains only layout data.

A failed check certifies a difference in a canonical operand. The numerical
output might still agree, for example after a simultaneous reordering of
both contracting lists on small integer inputs. The multi-axis test suite
exercises this distinction explicitly. Empty output spaces can likewise
hide an operand difference.

## Concatenation and reduction

The [shard reduction proof](reductions.md#why-regrouping-is-sound) uses the
same typed indices and models arbitrary ordered binary reduction trees,
including inserted identities and exact storage of intermediate sums.

## Stateful attention and numerical sensitivity

The [cache invariant](qwen.md#incremental-cache) concerns only the observed
prefix. A legal trace permits varying append lengths. The [GQA dot
certificate](qwen.md#compact-products) covers all ordered input pairs.
A separate [intervention theorem](../StableHLO/Intervention.lean) locates
an influential scalar if two full deterministic plans disagree. For one
captured score, [integer arithmetic](../StableHLO/Binary32.lean) proves
the exact dyadic sum and its unique nearest finite binary32 encoding.

[The inline attention proof](../StableHLO/GQAInline.lean) commutes
transposition with head expansion and transports tensor equality through a
common consumer. It also handles JAX's batch-one squeeze and axis restoration
around a dot. The [graph pass](attention.md) checks the rest of the program
structurally, with markers for the proved regions.

[RoundedSum](../StableHLO/RoundingOrder.lean) uses the same ordered
schedules as reduction but replaces the associativity assumption with a
finite nearest-even relation. Any two evaluations of one tree agree
on the numerical result. Two different trees can produce 0 and 1
on the [same eight-term input](../examples/attention/roundoff/score.lean).

## Activation orders and packed integer parameters

[Gather](../StableHLO/Gather.lean) proves that moving coefficient `i` to
slot `p[i]` removes a bijective activation Gather. Its schedule theorem
allows independent zero-padded reductions up to K = 65,535. The
[byte verifier](../StableHLO/GatherBuffer.lean) checks every dense index,
row-major coefficient and little-endian signed row sum. A coefficient
mismatch yields a distinguishing pulse for every allowed reduction tree.
A wrong sum is visible even when all signed activations vanish.

The [compiler gate](gather.md) first replays a conditional theorem and
then runs the extracted data predicate on the actual buffers using
compiled Lean. A [four-term counterexample](../examples/gather/Saturation.lean)
shows why a signed 16-bit pair saturation would violate the contract.

[GatherNarrow](../StableHLO/GatherNarrow.lean) makes the saturating
operation explicit. Two strided byte slices feed exact i32 products,
a signed-word clamp, an arbitrary i32 addition tree and zero-point
compensation. Both the ordered and packed layouts preserve affine
semantics when the coefficient scan on the respective layout succeeds.
[GatherCensus](../StableHLO/GatherCensus.lean) proves the converse.
In this model, matching all physical window probes is equivalent to
agreement for all U8 activations and zero points. Its decoder uses signed
remainders and sums at most 130 windows. The [model experiment](census.md)
compares both layouts to all 168 projections in one ONNX export.

## Trust boundary

Lean checks theorems about these definitions. The library imports only Lean's
bundled modules. `tests/Audit.lean` checks transitive axiom dependencies of
library theorems against `propext`, `Quot.sound` and `Classical.choice`.
`scripts/replay.py` additionally checks public theorem roots with Nanoda,
including the dependencies present in the export.

The MLIR and JSON parsers, attribute extraction, compiler, executable,
certificate text generation and external interpreter are ordinary software.
Review the extracted request and generated definitions against the source
program. Independently checking a certificate removes reliance on the native
validator for the stated theorem. It does not establish that the statement
matches the program one intended to validate.
