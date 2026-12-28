# Split a StableHLO reduction across row shards

A calibration job has four signed-byte batches with 128 feature columns.
The original JAX function concatenates them, widens the result to i32 and
sums each column. The replacement computes four independent vectors and
adds them pairwise. This exposes a boundary where a runtime could merge
partial statistics instead of collecting all examples at one worker.

| Property | [Joined JAX program](../examples/mlir/reduce_calibration.mlir) | [Independently lowered JAX target](../examples/mlir/reduce_local_calibration.mlir) |
| --- | --- | --- |
| Input | 4 × `[4194304,128]` i8 | Same |
| Inputs to the final aggregation | `[16777216,128]` i32 after widening | 4 × `[128]` i32 |
| Logical elements at that boundary | 2,147,483,648 | 512 |
| Output | One `[128]` i32 vector | Same |

The large example uses abstract shapes only. These counts describe IR values.
The local reductions still read the input shards. Whether buffers are
materialized, workers communicate or execution is faster depends on the
backend and deployment.

## Run the pass or check a separately generated target

From the repository root, build with `lake build` and use the
[optional pinned Python environment](../README.md#check-jax-stablehlo-directly).

```sh
demo=$(mktemp -d)
src=examples/mlir/reduce_calibration.mlir
python tools/split_reduce.py "$src" > "$demo/generated.mlir"
python tools/split_reduce.py "$src" --candidate examples/mlir/reduce_local_calibration.mlir \
    --emit-lean > "$demo/Calibration.lean"
lake env lean -DwarningAsError=true "$demo/Calibration.lean"
python tools/replay_reduce.py --all
python tools/split_reduce.py examples/mlir/reduce_float_join.mlir  # expected exit 2
```

[split_reduce.py](../tools/split_reduce.py) clones the checked reducer for
each shard. It repeatedly pairs adjacent results, carrying an odd final
shard forward. The default merge tree has depth `ceil(log2(number of shards))`.
With `--candidate` the tool accepts other binary groupings in source order.
It reparses the exact two modules and reconstructs the target tree from
SSA dependencies. A successful [certificate](../examples/Calibration.lean)
contains that tree, the initial scalar, both axes, operator profile, input
shapes, concatenated shape and result shape.

The tool emits MLIR, or Lean with `--emit-lean`, only after a successful
kernel replay. The JSON report goes to stderr. Exit 0 means the restricted
rewrite was proved. Exit 2 leaves stdout empty and covers unsupported
graphs, unmet preconditions and replay failures. A refusal can identify a
limitation of the supported fragment. It does not by itself disprove a
rewrite. This command is independent of the two-path `shlo-check` CLI.

## Supported single-result profiles

| Profile | Input | Operation at every internal node | Required scalar identity |
| --- | --- | --- | --- |
| `sumI8` | signed i8 widened by `convert` to i32 | i32 `add` | 0 |
| `maxI32` | signed i32 | `maximum` | −2,147,483,648 |
| `minI32` | signed i32 | `minimum` | 2,147,483,647 |
| `anyI1` | Boolean | `or` | false |
| `allI1` | Boolean | `and` | true |

The [reader](../tools/reduce_mlir.py) accepts a public single-block
`@main` with at least two static, unencoded inputs of shapes `[rowsᵢ, *tail]`
and one output of shape `tail`. All inputs have the same dtype. The source
must concatenate every argument once, in order on axis 0, and reduce over
`[0]` after any required widening. The reduction region must apply exactly
the indicated binary operation to its two scalar block arguments and return
that result. Captured operands, extra computation, unknown attributes,
mixed precision and nonunit initial values fail validation.

The target has one local reduction per input. Only exact per-shard widening
and binary merges with the same operator are allowed. Every nonconstant
intermediate has one consumer. Constant identities may be shared or repeated.
Reordered, unused and duplicated shards are refused. The fragment includes
empty shards, zero-size trailing dimensions and vectors reducing to scalars.
It excludes all floating-point reductions and unrestricted i32 addition.

## Why regrouping is sound

[StableHLO concatenate](https://github.com/openxla/stablehlo/blob/v1.13.5/docs/spec.md#concatenate)
preserves argument order. [Reduction.lean](../StableHLO/Reduction.lean)
defines concatenation by indexing into either half of a row range.
`Shard.column_concatenate` proves that fixing any trailing coordinate reads
exactly the per-shard row lists in sequence.

[StableHLO reduce](https://github.com/openxla/stablehlo/blob/v1.13.5/docs/spec.md#reduce)
permits any full binary tree whose data leaves retain lexicographic order,
with copies of the initial value inserted throughout. `Schedule.eval_eq`
covers all those trees using associativity and both unit laws.
`Schedule.split` substitutes all the local trees into the merge tree and
proves equality to the source under **independently chosen** schedules.
An empty shard contributes the identity. Changing the shard order would
add a commutativity obligation in this argument. `Reducer.reordered`
proves a separate sufficient condition for such permutations.

StableHLO leaves many [integer overflow cases](https://github.com/openxla/stablehlo/blob/v1.13.5/docs/spec.md#errors)
implementation-defined. [ReductionKinds.lean](../StableHLO/ReductionKinds.lean)
bounds every subtree of a widened sum with `n` data leaves between `−128n`
and `127n`. The shard row counts together must be at most **16,777,216**.
At that boundary the smallest possible sum equals −2³¹. One more copy of
−128 would underflow. `Sum.exact` proves every node survives signed i32
storage unchanged. The result relies on no assumption about how overflow
is handled. The row cap applies per column, independently of column count.

[Request.correct](../StableHLO/ReductionRequest.lean) checks the literal
request and quantifies over all contents, all output coordinates and all
valid local and source schedules. It proves agreement with the canonical
column result and exactness of all stores on both paths. The library
uses the existing shape-indexed tensor model. Its mathematical correspondence
to the specification, MLIR parsing, operation recognition, certificate
generation, JAX and the interpreter are external review boundaries.

## A measured reason to reject floating-point addition

Give four one-row shards the f32 values `[33554432, 1, -33554432, 1]`.
In a left fold, the first unit can be rounded away before the two large
terms cancel. The last one survives. In the pairwise split both units
round away. Both evaluation orders preserve shard order.

| Measured locally with the pinned JAX wheel | [Joined](../examples/mlir/reduce_float_join.mlir) | [Split](../examples/mlir/reduce_float_parts.mlir) |
| --- | ---: | ---: |
| StableHLO reference interpreter | 1 | 0 |
| JAX CPU | 1 | 0 |

These numbers document one execution. The CPU is free to choose a
different schedule. [replay_reduce.py](../tools/replay_reduce.py) reports
the engines separately and checks that the pass refuses the source.
Its `--all` suite also executes 30 exact graph pairs, six per supported
profile, comparing original and emitted MLIR against NumPy, JAX CPU,
the JAX source function and the StableHLO interpreter. Regenerate the
four fixtures with `python tools/replay_reduce.py --export`.

The [negative tests](../tests/test_reduce.py) include type-correct wrong
reducer regions, changed constants, transposed merge order and injected
kernel failures. They also check that a freshly generated certificate matches
the one committed in this repository. `python3 scripts/replay.py` includes
that concrete theorem in the Nanoda export alongside public library roots.
