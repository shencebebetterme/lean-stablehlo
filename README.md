# lean-stablehlo

A Lean 4 translation validator for static StableHLO tensor layouts. It checks
whether two chains of reshape, transpose and broadcast_in_dim read the same
input coordinate at every output coordinate. A mismatch produces a concrete
input pulse and result coordinate. A bounded search that runs out of fuel
returns **unknown**.

Run `scripts/check.sh` with [Elan](https://github.com/leanprover/elan)
to build with Lean 4.35.0, audit theorem dependencies and replay the library
through `leanchecker`. No third-party Lean packages are required.

The semantics are handwritten from the [StableHLO specification](https://openxla.org/stablehlo/spec).
Proofs cover static unquantized index transformations. They do not establish
the behavior of a parser, device kernel or compiler implementation.

[Counterexample](tests/Examples.lean) · [Checker](StableHLO/Check.lean) · [Axiom audit](tests/Audit.lean)
