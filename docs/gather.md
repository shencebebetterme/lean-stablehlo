# Eliminate an activation Gather with checked parameter packing

[简体中文](gather.zh-CN.md) · [CLI](../tools/fuse_gather.py) · [Small example](../examples/gather/source.mlir) · [Run all 168 Qwen projections](qwen-gather.md)

A model converted for a particular CPU can reorder the last activation
axis before several integer products. On a backend with exact signed
byte products and i32 accumulation, that run-time Gather can move into
offline weight packing. The executable ABI changes, so the gate checks
the serialized program **and** the bytes destined for the new parameters.

## Try the compiler gate without a model

Use Python 3.13, Lean from `lean-toolchain` and fresh output paths.

```sh
lake build
python -m pip install --only-binary=:all: -r requirements-iree.txt
python tools/replay_gather.py --backend both --out gather-run
python tools/fuse_gather.py gather-run/source.mlir --weights gather-run/weights.npz \
  --inputs gather-run/inputs.npz --backend both --out gather-checked
lake env lean gather-checked/certificate.lean
python tools/fuse_gather.py gather-run/source.mlir --weights gather-run/weights.npz \
  --candidate gather-checked --check
```

The first command-line demo checks a three-cycle with the StableHLO
interpreter, XLA, IREE and a centered i64 calculation. The output directory
also contains two deliberately bad candidates. Each has the correct types,
shapes and target code. Try the first refusal and replay its certificate.

```sh
status=0
python tools/fuse_gather.py gather-run/source.mlir --weights gather-run/weights.npz \
  --candidate gather-run/stale --emit-lean > gather-run/refused.lean || status=$?
test "$status" = 1
lake env lean gather-run/refused.lean
```

| Candidate | Input that exposes the bug | Source | Candidate |
| --- | --- | ---: | ---: |
| `stale` retains the original row bytes | All 128 except 129 at K index 1, zero point 128 | 1 | 2 |
| `wrong_sum` increments one stored sum | All 128, zero point 127 | 10 | 11 |

## Use an exported projection

[The JAX producer](../tools/gather_gate.py) illustrates the accepted
standalone `@main`. StableHLO text, ordinary MLIR bytecode and a portable
artifact from `jax.export` are supported. A full JAX serialization envelope
contains a separate calling convention and is outside this interface.

* The input ABI is a positive static `ui8[B,M,K]`, scalar `ui8` zero point
  and one or more `i8[N_i,K]` matrices. Put those matrices in
  `weights.npz` as `w0`, `w1`, … in argument order. Transpose ONNX's
  `[K,N_i]` matrices first. The weight zero points must all be zero.
* One constant i32 permutation gathers along K. Each branch subtracts
  128 after conversion to i16, narrows to i8, computes a signed dot
  with i32 result and adds the broadcast zero-point correction.
  The signed weights are summed over K. Use two DEFAULT precision
  entries or omit the precision on every dot. The checker preserves that
  distinction and rejects custom algorithms, sharding and other graph paths.
* The new ABI takes the **raw** activation and zero point, followed by
  `bank: i8[sum(N_i),K]` and `sums: i32[sum(N_i)]` from `packed.npz`.
  A single dot and correction feed contiguous output slices, preserving
  port order and all `i32[B,M,N_i]` result types.
* With `--candidate DIR` the tool reads `optimized.mlir`, `optimized.mlirbc`
  or `optimized.stablehlo` to match the input container, plus `packed.npz`.
  It ignores any prior report or certificate. Otherwise it proposes both.
  `--out` publishes a fresh directory after all requested checks. Use
  `--check` for CI or `--emit-lean` to print a replayable theorem.
* Optional `--inputs` takes an NPZ with `activation` and `zero` in the above
  ABI. Choose `--backend xla` (default), `iree` or `both`. Each output is
  compared bytewise to a centered i64 NumPy calculation on the original
  order. With `--out` the compiler artifacts are saved as HLO and/or VMFB.
  Only process trusted files. Compilation and native execution are unsandboxed.

Read JSON on stderr. Exit 0 accepts the exact signed-dot contract. Exit 1
identifies an actual mismatched coefficient or sum and constructs a local
witness. Exit 2 means invalid input, unsupported IR or validation failure.
Exit 3 rejects a requested signed-word pair check. Exit 4 reports a numerical mismatch during optional execution. Refusals
publish no directory. Check data again whenever the parameters change.

## Check a narrower CPU lowering

If a candidate backend saturates each adjacent pair of products to a
signed 16-bit word, add `--pair-guard raw` or `--pair-guard centered`.
This optional check covers the **packed** bank, assumes even K and pairs
`(0,1), (2,3), …` within each row. The two flags refer to the bytes used
*before* any column-sum correction.

| Product operands for weights a and b | Fits for all u8 activations x, y exactly when | Witness on refusal |
| --- | --- | --- |
| `raw` uses x, y | −128 ≤ a + b ≤ 128 | x = y = 255 |
| `centered` uses x − 128, y − 128 | a and b are not both −128 | x = y = 0 |

[GatherPair.lean](../StableHLO/GatherPair.lean) proves these conditions
are necessary and sufficient and connects the native scan to every pair
in the bank. NumPy cross-checks using the extrema of each product. A
refusal identifies the row, port, K position, two weights, exact sum
and clipped result. `--emit-lean` replays the local overflow witness.

The guard only checks this one possible narrowing. It does not certify
the backend's chosen pairing, compensation, remaining accumulator widths
or implementation. The default StableHLO theorem assumes an exact signed
dot. A backend that first rewrites the dot to use raw unsigned bytes
would also need the corresponding change in zero-point correction.

## Why placement direction matters

Write `p[i]` for the original gathered index, `w[i]` for a coefficient in
an ordered source row and `v[k]` for its new row. The placement equation is
**`v[p[i]] = w[i]`**. For the three-cycle `p = [1,2,0,3]`, the row
`[1,2,3,4]` becomes `[3,1,2,4]`. A forward read with the same permutation
would incorrectly yield `[2,3,1,4]`.

```text
Σᵢ (u[p[i]] − z) · w[i]
  = Σₖ (u[k] − z) · v[k]
  = Σₖ (u[k] − 128) · v[k] + (128 − z) · S
S = Σₖ v[k]
```

[Gather.lean](../StableHLO/Gather.lean) proves the permutation equation,
slice offsets and both witnesses. [Projection.lean](../StableHLO/Projection.lean)
supplies exact i32 arithmetic for **1 ≤ K ≤ 65,535**, including intermediate
sums and correction. Source and target may use different binary trees,
orders and zero seeds. The premise excludes any narrower intermediate
saturation. [Saturation.lean](../examples/gather/Saturation.lean) checks a
four-element example where valid packing changes a pair-saturating result
from 6 to 1,140.

[GatherBuffer.lean](../StableHLO/GatherBuffer.lean) proves
`Request.verify_spec`. Acceptance entails every dense index matches the
swap sequence, every original weight byte lands at its prescribed position,
every signed little-endian sum is correct and all accesses are in range.
The kernel checks the **conditional** `Request.Correct` theorem for the
observed shapes, slices and swaps. The compiled Lean checker evaluates its
premise on concrete files. NumPy independently checks the inverse read and
sums. For a small fully kernel-evaluated binding see
[the Lean fixtures](../tests/Gather.lean).

The proof starts at the extracted row and buffer semantics. MLIR reading,
NPZ decoding, Python orchestration, native evaluation, the link to ONNX
and both CPU compilers remain trusted or differentially tested. The
[StableHLO Gather](https://openxla.org/stablehlo/spec#gather),
[ONNX Gather](https://onnx.ai/onnx/operators/onnx__Gather.html) and
[MatMulInteger](https://onnx.ai/onnx/operators/onnx__MatMulInteger.html)
specifications describe the source operations.
