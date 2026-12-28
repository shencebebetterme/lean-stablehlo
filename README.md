# lean-stablehlo

[简体中文](README.zh-CN.md)

**Check whether a layout rewrite preserves every tensor value.** A Lean 4
translation validator compares two static chains of StableHLO `reshape`,
`transpose` and `broadcast_in_dim`. It can emit a Lean source proof for either
equivalence or a concrete counterexample.

## Try the attention mask rewrite

An attention mask starts as a 4096 × 4096 matrix. An existing path broadcasts
to `[batch, head, query, key]` and transposes. A compiler wants to broadcast
directly into `[batch, query, head, key]`.

| Path | StableHLO attributes | Result shape |
| --- | --- | --- |
| Before | Broadcast `[2,3]` then transpose `[0,2,1,3]` | `[4,4096,32,4096]` |
| After | Broadcast `[1,3]` | `[4,4096,32,4096]` |

With [Elan](https://github.com/leanprover/elan) installed, run the following commands.

```sh
lake build
.lake/build/bin/shlo-check --limit 0 examples/attention.json
.lake/build/bin/shlo-check --emit-lean examples/attention.json > /tmp/Attention.lean
lake env lean /tmp/Attention.lean
```

The checker accepts by symbolic normalization with the scan disabled. The
kernel replays the certificate from attributes to a statement for every
possible tensor. Neither step materializes the 2,147,483,648 output values.
The rewrite eliminates an IR operation. Actual memory traffic depends on the
compiler and backend.

## Catch a bad rewrite

```sh
.lake/build/bin/shlo-check examples/cycle.json   # expected exit 1
```

Applying transpose `[1,2,0]` twice to a 2 × 2 × 2 cube keeps the shape.
However, result `[0,1,0]` reads input `[1,0,0]` rather than `[0,1,0]`. Set
only input offset 4 to one to reproduce the discrepancy. Two transposes
cancel whenever their permutations are inverses.

## Check real StableHLO

The [checked-in MLIR](examples/mlir) comes from JAX abstract lowering. The
optional reader uses MLIR's parser and verifier and follows the actual SSA
operands. It rejects side computations, dynamic dimensions, quantized types,
unsupported attributes and mismatched input signatures.

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-mlir.txt
python tools/check_mlir.py examples/mlir/mask_before.mlir examples/mlir/mask_after.mlir
python tools/check_mlir.py --dump-json examples/mlir/cycle_before.mlir examples/mlir/cycle_after.mlir
scripts/check.sh --all
```

`--dump-json` displays the imported attributes. `--emit-lean` reifies them
as a Lean theorem to check locally. The certificate covers those attributes.
MLIR parsing and translation remain outside the proof.

The [differential test](tests/differential.py) executes both modules on
distinct integer labels with [StableHLO's reference interpreter](https://openxla.org/stablehlo/reference)
and checks every counterexample again with a one-hot tensor. For seed
`20261228` the default 192 pairs contain 142 equivalent rewrites and 50
counterexamples. The optional tests also run a smaller mask and the 3-cycle
on JAX CPU.

## Contract

Pass a [JSON object](examples/attention.json) with one shared input shape
and two arrays of operators. Each operator names its result `shape` and
relevant attributes. An empty array is the identity. The JSON schema
represents a fixed element type and static dimensions.

| Exit | Status | Meaning |
| ---: | --- | --- |
| 0 | `equivalent` | Both paths read the same input at every output position |
| 1 | `different` | The two source coordinates differ at the reported output |
| 2 | `invalid` | Unsupported operation, malformed request or incompatible shapes |
| 3 | `unknown` | The scan budget was exhausted without a counterexample |

For mixed chains, `--limit N` caps a row-major scan at N positions, default
65,536. A matching prefix cannot produce an equivalence verdict. Use
`--emit-lean` before other options for a standalone theorem on decisive
results. Large scans may require additional resources to replay. Use
`scripts/check.sh` to run the proof build, audit, kernel replay and integration
tests with Lean 4.35.0 and Python 3.10+. No third-party Lean packages are needed.

The semantics are handwritten from the
[StableHLO specification](https://github.com/openxla/stablehlo/blob/v1.13.5/docs/spec.md).
Proofs cover static unquantized index transformations, including scalars
and empty index spaces. They exclude text parsing, device kernels and compiler
implementations.

[Checker](StableHLO/Check.lean) · [Certificate schemas](StableHLO/Certificate.lean) · [Axiom audit](tests/Audit.lean)
