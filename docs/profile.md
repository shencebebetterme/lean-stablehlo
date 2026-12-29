# Will a deployment profile satisfy the exported shape guards?

[简体中文](profile.zh-CN.md)

The [JAX example](../tools/profile_export.py) takes a matrix of shape
`[b, 4*k]` and bias `[1, 1, 4]`. It reshapes the matrix into `[b, k, 4]`,
adds the broadcast bias and slices the first two blocks along axis 1.
The output shape is `[b, 2, 4]`. The export bounds are `1 ≤ b ≤ 3` and
`2 ≤ k ≤ 5`. A deployment system that keeps only the minimum and maximum
widths 8 and 20 admits **27 additional shapes**. For instance, `[1,9]`
fails the divisibility assertion even though both endpoints pass.

## Check a profile and its certificate

The offline path needs Python 3 and the local Lean toolchain. It takes
the source constraints from the JSON request.

```sh
lake build
p=examples/profile
python3 tools/check_profile.py "$p/aligned.json"
python3 tools/check_profile.py --emit-lean "$p/aligned.json" > /tmp/Aligned.lean
python3 tools/check_profile.py --verify-lean /tmp/Aligned.lean "$p/aligned.json"
python3 tools/check_profile.py --verify-lean "$p/dense.lean" "$p/dense.json"  # exit 1
python3 tests/test_profile.py
```

To check the actual source export too, install the pinned MLIR dependencies
with Python 3.13 and use the matching pair of
[positive](../examples/profile/aligned-mlir.lean) and
[negative](../examples/profile/dense-mlir.lean) certificates.

```sh
python3 -m pip install -r requirements-mlir.txt
export JAX_PLATFORMS=cpu
p=examples/profile
python3 tools/profile_export.py > /tmp/export.mlir
cmp /tmp/export.mlir "$p/export.mlir"
python3 tools/check_profile.py --mlir /tmp/export.mlir --verify-lean "$p/aligned-mlir.lean" "$p/aligned.json"
python3 tools/check_profile.py --mlir /tmp/export.mlir --verify-lean "$p/dense-mlir.lean" "$p/dense.json"  # exit 1
python3 tests/profile_differential.py
```

| Exit | JSON on stdout | With `--emit-lean` |
|---|---|---|
| 0 | `preserved`, number of shapes | Proof for the entire grid |
| 1 | `rejected`, witness and reason | Proof of the witness, failed condition and failure of whole-grid preservation |
| 2 | No verdict, diagnostic on stderr | No certificate |

A verified negative certificate still exits 1. On every verdict the CLI
replays its own generated source using Lean with warnings treated as errors.
`--verify-lean FILE` first compares the entire supplied file byte-for-byte
against the regenerated certificate. The candidate is read only as data.
An extra newline in the request, MLIR or certificate, or switching between
JSON-only and MLIR modes, yields `certificate mismatch` and exit 2. A
modified graph or malformed request may fail earlier, also with exit 2.

The CLI hashes the same input byte snapshots it parses. SHA-256 values in
the certificate header and JSON report belong to the **external verifier**.
Lean checks the concrete arithmetic request. Running Lean on a file directly
skips the raw-input check and can execute arbitrary Lean commands.
Use `--verify-lean` for supplied files. Digests establish correspondence
with the given inputs, without authenticating their origin.

## Input and theorems

The JSON object has four required fields. Extra keys and duplicates fail.
Every integer and axis endpoint must fit a nonnegative signed i32.

* `batch` and `width` each contain `first`, positive `step` and `steps`.
  Values are `first + step * index` for **0 through steps inclusive**.
  Zero steps gives a singleton. The two axes vary independently.
* `source` gives positive `max_batch`, `min_blocks`, `max_blocks`, `block`
  (C), `bias` (D) and `rows` (R). Input width must equal C times an
  integer k in the indicated range. Batch and k start at one or above.
* `target` gives the proposed positive `block`, `bias` and `rows`.
  Deployment must accept the original bias type and produce the same
  shape. A change can violate this conservative contract even if a
  different compiler rule would justify it.

[Request.iff_probes](../StableHLO/Profile.lean) reduces the entire grid
to its lower corner, next width (if any) and upper corner. Divisibility
of both initial widths gives divisibility of the step and all subsequent
widths. Batch and quotient bounds are monotone. The largest offline
test covers 99,999,999,000,000,000 index pairs.

`Request.iff_executes` proves equivalence to the signed guard comparisons
and the result of shape inference. `Layout.output` checks reshape element
count, bias input type, broadcast feasibility and slice limit before
returning the inferred shape. The conservative layout equality follows
from the input and output types. `Request.same_reads` compares independent
source and deployment addresses for every output coordinate `(n, r, c)`.

| Operand | Source reshaped view | Direct deployment view |
|---|---|---|
| Matrix | `(n * (width / C) + r) * C + c` | `n * width + (r * C + c)` |
| Bias | `0` for D = 1, otherwise `c` | `c % D` |

Both addresses agree and stay in bounds. The certificates prove the grid
index count, verdict and operational consequence. A positive certificate
also proves address agreement. A negative certificate proves membership,
the concrete shape, the failed condition behind the diagnostic, and failure
of the operational check at that shape. `python3 scripts/replay.py`
independently checks the library and regenerated offline proofs with Nanoda.

## Import boundary and differential test

The [reader](../tools/profile_export.py) supports a closed JAX 0.8.2
family. It verifies MLIR, reads C, D and R from the types and traces every
public `@shape_assertion` predicate to its signed comparison, scalar
constants, matrix dimensions and corresponding quotient or remainder.
When C = 1, JAX omits the redundant remainder assertion. Diagnostic strings
supply no bounds. A fresh export must also match the entire generic MLIR
printer output without debug locations, including helper bodies, the
call into the wrapped graph, reshape, broadcast, add and prefix slice.
Even equivalent lowerings may fail this strict comparison.

For the main export, JAX rejected 93 of 105 shapes at its call boundary
and returned 12 outputs exactly matching NumPy. Two more exports cover
C = 8 with singleton bias and C = 1. Across all three, 16 outputs matched
and 102 shapes were rejected. The test replays all 118 Lean certificates
and refuses 14 valid-IR mutations, including changed dataflow, extra or
missing assertions and altered helper functions. The test includes
host-side checks and does not isolate the backend `shape_assertion` call.

Trust the JSON/MLIR readers, digest comparison, template correspondence,
JAX exporter and actual enforcement of the specified deployment grid and
target layout. The target is a layout description. No deployed target
binary is inspected. The proof uses mathematical naturals and integers.
Machine overflow, allocation limits, code generation, floating-point
values and arbitrary dynamic graphs remain outside it.
