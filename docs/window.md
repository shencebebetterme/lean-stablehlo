# Can a transposed cache drop negative-index handling?

[简体中文](window.zh-CN.md) · [Library](../StableHLO/Window.lean) · [Recorded graphs and proofs](../examples/window/)

A JAX program updates a rectangular patch of a cache with
`dynamic_update_slice`, reads a window of the updated cache with
`dynamic_slice`, and returns both tensors. A deployment transposes both
inputs, reverses the coordinate order, performs the write and read, then
transposes both results back. It can specialize the four signed index
corrections independently. The extents are static and the starting indices
are runtime scalars.

## An error hidden by repeated values

In the [failing CPU run](../examples/window/omitted.json), the cache is
4 × 5, the patch is 3 × 3 and the read window is 3 × 2. The starts are
`[-1, 7, 1, -1]` in write-row, write-column, read-row, read-column order.
For a negative row, JAX's lowered source adds the height once. The first
start becomes 3. StableHLO then shifts it back to 1 so the whole patch fits.
The faulty graph drops that addition and floors −1 at zero.

| Effective index or output | Source | Faulty deployment |
|---|---|---|
| Clamped write start | `[1, 2]` | `[0, 2]` |
| Clamped read start | `[1, 3]` | `[1, 3]` |
| Value at cache `[0,2]` | 11 | 11 |
| Origin at cache `[0,2]` | Original `[0,2]`, ID 2 | Patch `[0,0]`, ID 20 |
| Origin at view `[0,0]` | Patch `[0,1]`, ID 21 | Patch `[1,1]`, ID 24 |

Both writes change six values. Repeated rows hide the error at every one of
the 20 cache and six view outputs. A second run uses consecutive IDs across
the original matrix and the patch. These IDs identify logical input
coordinates. **Twelve cache cells and all six view
cells** now differ. The fault is an intentionally incorrect specialization
executed on XLA CPU. The StableHLO interpreter agrees with each individual
graph.

## Replay offline

Use the repository's Lean 4.35.0 toolchain and Python 3. The default
checker uses the standard library alone.

```sh
lake build
p=examples/window
out=$(mktemp -d)
python3 -S tools/check_window.py "$p/wrapped.json" --write "$out/Proof.lean"
python3 -S tools/check_window.py "$p/wrapped.json" --verify "$out/Proof.lean"
python3 -S tools/check_window.py "$p/saturated.json" --verify "$p/saturated.lean"
python3 -S tools/check_window.py "$p/omitted.json" --verify "$p/omitted.lean"  # exit 1
python3 -S tests/test_window.py
```

| Exit | Meaning |
|---|---|
| 0 | Both recordings match their modeled graphs and the deployment preserves all admitted starts. |
| 1 | `negative_start` gives a distinguishing start tuple and output cell. `observation_mismatch` locates a recorded word or ID inconsistent with its own graph. |
| 2 | Malformed or unsupported recording, `certificate mismatch`, failed replay or file error. |

Bare checks, `--write` and `--verify` use the same verdicts, including
exit 1 on a verified refusal. `--write` needs a fresh path. The JSON report
includes the number of admitted start tuples, measured offsets, output
word count, mismatch counts and raw input digest. With `negative_start`,
`detail` refers to the returned counterexample. It can differ from the
measured call even if both the recorded words and IDs matched.

The [issuer](../tools/check_window.py) hashes and parses one byte snapshot.
Adding a newline changes the proof even though it preserves the Lean record.
`--verify` compares bytes first. Only regenerated proof text goes to
`lean --trust=0`. The verifier treats supplied proof files as data. Running
Lean directly on untrusted text can execute commands.
[Independent replay](../scripts/replay.py) also checks all three regenerated
certificates with Nanoda.

## Which sign tests are necessary?

On an axis of size `n` with a nonempty window of size `w ≤ n`, the source
adds `n` to a negative start exactly once, then clamps into `[0,n−w]`.
The transposed implementation floors each scalar at zero after its
optional sign adjustment. It then uses StableHLO's upper clamp. An omitted
adjustment changes the effective start exactly when `w < n` and
`−n < start < 0`. For an inclusive interval `[lo,hi]` a sign test is
therefore required exactly when

```text
w < n  and  lo < 0  and  −n < hi
```

The failing write-row interval is `[-4,0]`. Its endpoints both agree.
Every interior point fails. [Plan.guard_iff](../StableHLO/Window.lean)
proves the four tests necessary and sufficient for every in-bounds output,
every admitted start tuple and arbitrary payloads. Necessity uses two
observations. A tagged patch locates the write in the full cache. A second
input labels every post-write cell by its cache coordinates so that the
first cell of the view reveals the read start. Both returned tensors matter.

* `signed32_exact` and `Plan.machine` connect signed i32 compare, add,
  selection and flooring to the index arithmetic. An unselected sum may
  wrap. The sum selected for a negative input fits.
* `Plan.probe_iff` proves that one unique-ID probe at a fixed start and
  cell detects exactly the disagreements observable with arbitrary
  payloads in this family. `sound` also derives in-bounds origins, a
  unique source ID and the corresponding recorded input word for every
  measured output. The [positive proof](../examples/window/wrapped.lean)
  applies it to a concrete record.
* `Plan.specialize_iff` characterizes all 16 policies. `least` proves that
  every correct policy retains every sign test in the synthesized one.
  The [saturated case](../examples/window/saturated.lean) drops all four.
  The write fills the height, the columns are nonnegative and the read row
  always clamps to zero.
* The [negative proof](../examples/window/omitted.lean) separately verifies both
  observations, refutes uniform equivalence, identifies the cell and both
  IDs, and proves that the ordinary words match. A corrupted observation
  alone proves only a replay failure.

## Recompile the smallest safe policy

With Python 3.13 and the [pinned CPU dependencies](../requirements-mlir.txt),
run these commands from the project root after `lake build`.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements-mlir.txt
out=$(mktemp -d)
.venv/bin/python tools/capture_window.py --out "$out/records"
.venv/bin/python tools/capture_window.py --specialize "$out/records/omitted.json" --out "$out/fixed"
python3 -S tools/check_window.py "$out/fixed/specialized.json" --verify "$out/fixed/specialized.lean"
.venv/bin/python tests/window_differential.py
```

The [compiler](../tools/capture_window.py) regenerates both graphs from
validated numeric inputs, checks that the measured source was reproduced,
and replays the fresh certificate before writing it. The new JSON contains
the exact deployment module under `target.stablehlo`. Its proof binds this
new recording. The faulty and repaired policies each keep three sign
tests. The repair moves the test from the write column to the write row.
Minimality concerns sign handling in this family. Runtime speed is unmeasured.

The [differential suite](../tests/window_differential.py) runs every tuple
in these profiles on XLA CPU, with both ordinary inputs and unique IDs.
It checks both programs against independent NumPy slice assignment.

| Profile | Tuples | Different origins | Different origins hidden by equal words |
|---|---:|---:|---:|
| Wrapped | 4,320 | 0 | 0 |
| Saturated | 3,240 | 0 | 0 |
| Omitted | 4,320 | 2,592 | 1,944 |
| Repaired | 4,320 | 0 | 0 |

The suite also compares 374 boundary cases with the StableHLO interpreter
and NumPy, including both i32 extrema, and refuses 12 valid-IR mutations.
For all 16 sign policies on another rectangular example, one positive
measured tuple agrees even on IDs. With all four intervals widened to
the signed i32 range, 15 policies fail. The suite replays all 16 Lean
certificates and runs each returned counterexample on both engines.
Another 36 CPU recordings vary the extents, payloads, policies and
intervals, including 1 × 64 and 64 × 1 caches. All 15 approvals and 21
refusals match a separate enumeration of the per-axis offsets.

## Recording and trust boundary

Each UTF-8 JSON object is at most 128 KiB. Unknown and duplicate keys fail.
The [offline reader](../tools/window_ir.py) matches the full printed source
and target against a closed family from JAX 0.8.2, including types, constants,
signed comparisons, operand order, transposes and returns. It infers the
policy from the target graph. An equivalent graph printed differently may
fall outside the family.

| Fields | Contract |
|---|---|
| `format`, `backend`, `jax`, `jaxlib` | `jax-window-v1`, `cpu`, `0.8.2`, `0.8.2` |
| `starts`, `intervals` | Four signed i32 starts and four inclusive endpoint pairs in the order above. Each measured start must be admitted. |
| `original`, `patch` | Rectangular nonempty i32 matrices with at most 64 cells each. Patch and view fit inside the cache. |
| `source`, `target` | Each has `stablehlo`, `words` and `probe`. Both runs contain `cache` and `view` matrices. IDs start at zero in row-major order across the original and patch. |

Trust the capture, JSON decoding, graph-template correspondence, digest
comparison and deployment enforcement of the profile. The hash provides
byte binding without authenticating the producer. The model is limited
to this rank-two write/read pair and the specified transpose family.
General graph semantics, dynamic extents, backend code generation, memory
aliasing and arbitrary deployed binaries remain outside the proof.
