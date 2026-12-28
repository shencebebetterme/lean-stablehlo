# Integrating the validator

Use the validator as a check on candidate rewrites. Keep the original graph
unless the comparison is decisive and within the model's scope. Keep the
extracted request with the source modules for review. The CLI does not
modify MLIR files.

For leading-axis concatenation followed by reduction, use the separate
[shard reduction pass](reductions.md). It checks the arithmetic, reduction
body and merge tree of that fragment.

## Input formats

For a single shape-only path, use `examples/attention.json` as a template.
The required fields are `input`, `before` and `after`. The input is a list
of extents. Each path lists operators in execution order. An empty list
denotes identity. Shape and axis entries are nonnegative integers up to
2⁶³ − 1. Shapes have no dynamic extents.

| Operator | Required fields in addition to `op` |
| --- | --- |
| `reshape` | `shape` |
| `transpose` | `shape`, `permutation` |
| `broadcast_in_dim` | `shape`, `broadcast_dimensions` |

Every `shape` is the declared result shape. The validator rechecks it.
Unknown fields are rejected. Use unique JSON object keys and ordinary
decimal integers. The command uses Lean's bundled JSON parser, which can
collapse repeated keys. Treat inputs as local compiler artifacts.

For a contraction, see [qkt.json](../examples/qkt.json). Supply
`kind = "dot_general"`, `lhs_input`, `rhs_input`, `before` and `after`.
Each of the two programs has a result `shape` and a feed for each of
`lhs` and `rhs`. Each feed supplies an `ops` array, `batching_dimensions`
and `contracting_dimensions`. The dimension numbers apply **after** that
feed's operators have run. Element and precision settings are absent from
the JSON. Interpret the comparison under a common evaluator.

## MLIR input boundary

The optional reader accepts one public `func.func @main` in a module, one
basic block, one return value and ordinary static ranked tensors. It handles
a single unary path or two independent paths ending in `stablehlo.dot_general`.
The first argument must feed the left operand, the second the right operand.
Every operation must belong to the chain. The reader rejects unsupported
operations, extra uses, tensor encodings, dynamic shapes, quantized metadata,
unsupported attributes, different input types and changed dot precision.
An explicit precision list needs one entry per operand, as required by
[StableHLO 1.13.5 dot_general C11](https://github.com/openxla/stablehlo/blob/v1.13.5/docs/spec.md#dot_general).
The importer checks this even when the MLIR verifier accepts a shorter list.
It permits single-device JAX partition/replica metadata and result labels.
The dtype allowlist is in [check_mlir.py](../tools/check_mlir.py).

```sh
. .venv/bin/activate
python tools/check_mlir.py --dump-json examples/mlir/qkt_before.mlir examples/mlir/qkt_after.mlir
python tools/check_mlir.py --emit-lean examples/mlir/qkt_before.mlir examples/mlir/qkt_after.mlir > /tmp/CheckQKT.lean
lake env lean -DwarningAsError=true /tmp/CheckQKT.lean
```

Review the `rewrite` definition before using the theorem as evidence. The
`--dump-json` mode performs extraction only. Its exit status does not report
equivalence. Regenerate the layout and dot modules with
`python tools/export_examples.py`. Use `python tools/replay_reduce.py --export`
for the [reduction examples](reductions.md). For dense 2-D convolution
use `python tools/replay_conv.py --write-examples`. The separate
[convolution tool](convolution.md) can check a supplied candidate or
generate one by changing the convolution dimension numbers.

## CLI and statuses

```text
shlo-check [--emit-lean] [--limit N] FILE.json|-
```

Use `-` to read a single request from standard input. Standard output is a
JSON record by default. `--limit` bounds the number of row-major positions
examined per path comparison. The default is 65,536. There are two
comparisons for a dot. Zero disables enumeration of nonempty spaces.
Large symbolic cases can still be decisive. The limit is independent of
the request size and the cost of parsing or normalizing it.

| Exit | Status | Contract |
| ---: | --- | --- |
| 0 | `equivalent` | All output coordinates read the same input coordinate |
| 0 | `same_inputs` | Both canonical operand paths agree, so the ordered arguments to each dot agree |
| 1 | `different` | Output and two input coordinates identify a distinguishing one-hot tensor |
| 1 | `operand_mismatch` | A canonical operand differs. Inspect the side and coordinates before drawing numerical conclusions |
| 2 | `invalid` | The request, shape constraints or supported fragment checks failed |
| 3 | `unknown` | An exhaustive check did not fit within the scan budget |

The unary method is `normalize`, `axes` or `scan`. A reported offset counts
elements in lexicographic order from zero, independently of the device layout.
For decisive results `--emit-lean` prints a Lean definition and theorem instead
of JSON and preserves the exit code. A negative certificate still exits 1.
With a nondecisive result it prints JSON. Check the exit code before replay.
Large finite scans may require more resources than a symbolic proof.

## Generating a candidate

`tools/fold_transpose.py INPUT.mlir` accepts the same restricted dot
fragment as the validator. The chosen operand must end in a transpose.
Choose `--side lhs` or `--side rhs` (default). The script replaces the
transpose result with its operand, applying the old permutation to each
listed batch and contracting dimension on that side.

A legal MLIR graph can still be wrong. Free dimensions occur in operand
order and are absent from the dot's explicit attributes. Permuting two
equal-sized free axes can therefore survive shape verification. The
[negative example](../examples/mlir/swap_free_axes.mlir) contracts
`[4,3]` and `[2,2,3]` over the last axis. Dropping the transpose would
swap which source element contributes to result `[i,j,k]` and result
`[i,k,j]`. The candidate passes MLIR verification but fails Lean's
canonical operand check.

The script builds an untrusted candidate in memory, verifies and reparses
it, constructs a fresh JSON pair from the original and candidate, and calls
the validator. A successful `same_inputs` result is followed by a second
call with `--emit-lean` and by `lake env lean --stdin` to replay the
positive theorem. The default scan limit is zero in this tool. Raise
`--limit` for mixed layouts if needed.

- Standard output contains transformed MLIR on success, or the checked
  theorem with `--emit-lean`. No candidate goes to standard output on
  rejection. Use a fresh target when redirecting output.
- Standard error carries the JSON report. A successful report includes
  `kernel_replay = true`. Exit codes match the validator.
- Inputs are read-only. This is a prototype for reviewing and testing
  individual rewrites. The MLIR parser, graph mutation, request extraction
  and certificate generation are trusted software. Downstream arithmetic
  and scheduling are subject to the constraints in the [model](model.md).

## Broadcast fusion

```sh
demo=$(mktemp -d)
python tools/fuse_broadcast.py examples/mlir/mask_before.mlir > "$demo/fused.mlir"
python tools/check_mlir.py --dump-json examples/mlir/mask_before.mlir "$demo/fused.mlir"
python tools/fuse_broadcast.py --emit-lean examples/mlir/shared_key.mlir > "$demo/Keys.lean"
lake env lean -DwarningAsError=true "$demo/Keys.lean"
python tools/replay_mask.py
```

[The broadcast pass](../tools/fuse_broadcast.py) accepts one module in
the reader's fragment. It follows SSA producers from the function result
or from both operands of a terminal dot. It replaces every maximal run of
two or more adjacent transpose or broadcast operations containing at least
one broadcast. Consecutive broadcasts are eligible. A reshape ends the run.
Pure transpose runs and the dot attributes stay intact. Interleaved left
and right paths are processed independently. The pass returns code 2 if it finds no eligible run.

The emitted broadcast uses the original run input and the last result type.
Its axis mapping follows the [formal composition rule](model.md#fusing-a-run-inside-a-larger-path).
Rank-zero inputs, singleton extents and zero-sized tensors are supported.
The unary case needs an `equivalent` verdict. A dot needs
`same_inputs`, which compares the ordered reads under the same arithmetic
assumptions as the transpose fold.

Both passes use [the same release check](../tools/proof_gate.py). The MLIR
verifier checks the in-memory candidate, then the reader reparses and checks
both original and serialized candidate. The validator receives the extracted
JSON pair twice, once for the decision and once to emit a positive theorem.
Lean checks that theorem and reports its axioms before the script writes
the serialized MLIR or, with `--emit-lean`, the certificate to stdout.
The default scan limit is zero. Diagnostics are JSON on stderr. A mismatch,
an unsupported module, an inconclusive scan or a failed kernel replay leaves
stdout empty. Use a new path for shell redirection since the shell opens the
destination before the program runs.

The scripts only parse the supplied model and validate its proposed rewrite.
[replay_mask.py](../tools/replay_mask.py) separately executes small, locally
generated examples. It compiles the exact original and emitted text through
the CPU client in the pinned JAX wheel, executes both in the StableHLO
reference interpreter and compares with NumPy and the JAX function. It
also executes a deliberately incorrect candidate to confirm the witness.
The 2³¹-element mask and the large shared-key function are symbolic tests.

## Verification and differential tests

```sh
scripts/check.sh
python3 scripts/replay.py

# Optional environment from the README
. .venv/bin/activate
scripts/check.sh --all
python tests/differential.py --rounds 100 --seed 314159
```

The core script uses Lean 4.35.0 and Python 3.10+ without third-party
Python packages. The MLIR tests use the pinned Python 3.13 environment.
The [workflow](../.github/workflows/lean_action_ci.yml) exercises both.

The default unary corpus uses eight families per round. Its 192 pairs include
142 accepted candidates and 50 replayed mismatches under seed 20261228.
A second run with seed 314159 and 100 rounds checks 800 pairs. For tiny
tensors the reference interpreter receives unique integer labels, so an
output value identifies the source position. The test checks the reported
coordinates, offsets and a separate one-hot replay.

The dot suite has two batch, two free and two contracting axes per input.
For each of eight deterministic permutations, it tests an accepted rewrite,
a one-sided reordering with changed numeric results and a joint reordering
with equal integer results but changed access order. The numerical comparison
uses both the reference interpreter and NumPy einsum. These are differential
tests of finite examples. They do not prove the external implementations.

[The fusion suite](../tests/test_fuse.py) covers the two checked-in attention
examples, both sides of an interleaved dot, reshape boundaries, repeated
broadcasts, scalars, empty tensors and singletons. It also tests the proposer
on 36 five-operation chains with equal extents. These enumerate the six
injections from two axes to three and all six three-axis permutations.
Each generated pair goes through the zero-budget validator and reference
interpreter. Fault injection checks that a well-typed wrong proposal, an
unknown result and failed kernel replay all suppress publication.

## Integer projections and model integration

[The QKV gate](qkv.md) has its own narrow grammar for three shared-input
signed-byte dots. It emits a kernel-replayed theorem for both exact agreement
and a bad channel slice. The [MiniLM runner](minilm.md) uses this gate
inside the affine projection wrapper, checks actual ONNX partition boundaries
and records the CPU compiler's optimized HLO. Its offline tests use
`requirements-minilm.txt` and `python3 tests/test_minilm.py`.

For static activation permutations, the [Gather packing CLI](gather.md)
accepts a standalone shared-input projection module and a weight archive.
It validates both a new program and a new parameter ABI, including every
stored row sum. `python3 tools/replay_gather.py --backend both` exercises
the StableHLO interpreter, XLA and IREE on a three-cycle, stale weights and
a corrupted sum. Use `requirements-iree.txt` for this combination.
The [Qwen integration](qwen-gather.md) replaces all 168 integer projections
in a digest-pinned order repair. Its offline test uses
`python3 tests/test_qwen_gather.py` with the model dependencies.
The optional adjacent-pair guard uses exit 3 for a local clipping witness.

For a backend that explicitly clamps adjacent products to i16, the
[pair lowering CLI](census.md) validates emitted slices, products, clamp
and correction. Automatic mode keeps the activation Gather if the packed
bank can clip. An independent output-only decoder counts the unsafe pairs.
Use `python3 tools/replay_census.py --backend both` for a cancellation
example that hides 255 clipping events on the all-255 row.

## Grouped-query attention

[The cache and GQA gate](qwen.md#check-your-own-mlir) verifies the final
JAX StableHLO pair, checks a legal cache cursor if provided, and suppresses
MLIR output until the caller accepts either the live-prefix invariant or
the operand-only dot contract. `python3 tools/replay_gqa.py` runs the
interpreter and XLA on a captured scalar without any model dependencies.
The [Qwen runner](qwen.md#run-the-24-layer-model) uses the same gate inside
a real autoregressive decode. Its offline integration test is
`python3 tests/test_qwen.py` with `requirements-minilm.txt`.

For a whole attention function that includes the mask and softmax, use the
[attention translation validator](attention.md). It takes a single StableHLO
text file, raw bytecode or a JAX portable module. It can verify an external
candidate, replay one combined theorem and check compiled outputs on XLA or
IREE. In this CLI exit 3 requests explicit acceptance of operand equivalence
and exit 4 reports a runtime difference.
