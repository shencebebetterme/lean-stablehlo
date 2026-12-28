# Validate a rewrite inside an exported attention graph

[简体中文](attention.zh-CN.md) · [Command](../tools/rewrite_attention.py) · [Source graph](../examples/attention/source.mlir) · [Qwen results](../examples/attention/qwen.json)

The default pass moves a key transpose before head replication. The example
has two key heads, seven queries per key and a 26-token prompt. The
transpose now sees **3,328** elements instead of **23,296**. The
[Lean proof](../StableHLO/GQAInline.lean) gives this factor for arbitrary
positive extents and preserves the value read by every consumer. The count
describes the IR. Runtime, allocation and memory traffic depend on lowering.

## Run without weights

Use Elan with the repository toolchain and Python 3.13. Run from the root,
use new output directories and compile only trusted modules.

```sh
lake build
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements-iree.txt
python tools/replay_attention.py --backend both --out attention-run
python tools/rewrite_attention.py attention-run/portable/source.stablehlo \
  --inputs attention-run/inputs.npz --backend both --out attention-optimized
lake env lean attention-optimized/certificate.lean
```

For XLA alone install [requirements-mlir.txt](../requirements-mlir.txt)
and omit `--backend both`. The [producer](../tools/replay_attention.py)
exports the two products, additive mask and softmax together. It writes
three equivalent input containers under `attention-run/`.

| Source | Producer | Output |
| --- | --- | --- |
| `text/source.mlir` | JAX lowered StableHLO text | `optimized.mlir` |
| `bytecode/source.mlirbc` | MLIR `write_bytecode` | `optimized.mlirbc` |
| `portable/source.stablehlo` | JAX `mlir_module_serialized` | `optimized.stablehlo` |

The pass detects the format from the bytes. It preserves the portable
target version, 1.13.1 for this [JAX export](https://docs.jax.dev/en/latest/export/export.html).
Supply the embedded StableHLO payload separately from the outer serialized
JAX object. Raw MLIR bytecode here targets the pinned tools. See the
[StableHLO compatibility policy](https://openxla.org/stablehlo/compatibility).

The release bundle contains the optimized module, `certificate.lean` and
`report.json`. With inputs it also saves the optimized XLA HLO and/or
[IREE CPU](https://iree.dev/guides/deployment-configurations/cpu/) VMFB
files for both programs. IREE targets the host CPU. The report records
input hashes, compiler versions, the first differing index and bytes,
changed element counts and maximum absolute differences on finite pairs.
Each comparison uses the same backend on both sides and counts bit changes,
including signed zero. Compiler flags, CPU and versions can change results.

## Use a different graph

For a JAX function with a flat tuple of used f32 arguments, export from
the same environment as the pass.

```python
from pathlib import Path
import jax
from jax import export
import numpy as np

def model(q, k, v, bias):
    g = q.shape[1] // k.shape[1]
    keys = jax.numpy.repeat(k, g, axis=1).swapaxes(-1, -2)
    p = jax.nn.softmax(q @ keys + bias, axis=-1)
    return p @ jax.numpy.repeat(v, g, axis=1)

# Replace these with pre-scaled Q and K, V and additive bias if available.
rng = np.random.default_rng(8)
args = [rng.normal(size=(1, h, n, d)).astype(np.float32) for h, n, d in
        [(8, 3, 32), (2, 17, 32), (2, 17, 32), (1, 3, 17)]]
artifact = export.export(jax.jit(model))(*args)
Path("my.stablehlo").write_bytes(artifact.mlir_module_serialized)
np.savez("my.npz", **{f"arg{i}": x for i, x in enumerate(args)})
```

```sh
python tools/rewrite_attention.py my.stablehlo --inputs my.npz --out checked
python tools/rewrite_attention.py my.stablehlo \
  --candidate checked/optimized.stablehlo --check
```

The NPZ keys `arg0`, `arg1`, … follow the exported `@main` signature,
which can differ from the Python call for pytrees or unused arguments.
Supply exact dtypes and shapes. For bf16 store the bits as `x.view(np.uint16)`.
Leave out `--inputs` for translation validation alone. `--candidate` checks
a proposed final artifact in the original format, including portable
version. `--check` avoids publication. The command ends stderr with JSON.

| Exit | Meaning |
| --- | --- |
| 0 | Checks passed under the reported contract |
| 1 | Lean found a local counterexample. A later operation might mask it |
| 2 | Unsupported, invalid or failed verification or execution |
| 3 | Grouped product rewrite withheld pending `--allow-same-inputs` |
| 4 | Compiled outputs differ on the supplied inputs |

Nonzero status leaves no result directory. `--emit-lean` prints the replay
module alone on stdout and can return a negative certificate. Try this
typed control, whose expected exit is 1.

```sh
python tools/rewrite_attention.py examples/attention/source.mlir \
  --candidate examples/attention/tiled.mlir --emit-lean > counterexample.lean
lake env lean counterexample.lean
```

## What the validator checks

1. The [MLIR builder](../tools/attention_gate.py) proposes a candidate.
   The validator reads and verifies both serialized modules in a fresh
   context. A second stage also verifies its exact intermediate bytes.
2. The [matcher](../tools/attention_match.py) checks dimensions, axis order,
   dtypes, SSA uses and attributes. Each selected window is contiguous and
   its internal results have one use. In disposable copies, typed markers
   stand for corresponding windows. The [reader](../tools/attention_ir.py)
   compares all remaining operations, operands, types, attributes, dense
   constants, nested reduction bodies and return order. It excludes debug
   locations. It also compares generic MLIR and records a digest.
3. Each site becomes a Lean request. The kernel checks the conjunction
   and its axiom dependencies before any release. The [example report](../examples/attention/grouped.json)
   ties site positions and claims to artifact hashes. The [proof](../examples/attention/grouped.lean)
   concerns the extracted requests. Revalidate both artifacts to check
   the extraction. Parsing, context comparison, lowering and execution
   remain outside Lean.

The reader accepts a single public, static, single-block `@main` with
positive extents and a restricted pure StableHLO context. The rewrite
operands are `f32`, `bf16`, `f16`, `i8` or `i32`. Supported dots use two
DEFAULT precision entries or omit both. The candidate must preserve that
choice. Unknown attributes, control flow, custom calls, explicit algorithms,
sharding, shared temporaries, unmatched target windows and missing terminal
matches are rejected. The [tests](../tests/test_attention.py) change, among
others, a key to a value, a reduction body, a signed zero and return wiring.

### Default `hoist`

The source expands `[B,K,M,N]` with `broadcast_in_dim [0,1,3,4]` to
`[B,K,G,M,N]`, reshapes to `[B,K*G,M,N]` and transposes axes 2 and 3.
The [candidate](../examples/attention/hoist.mlir) transposes first.
`HoistRequest.correct_iff` characterizes equality and `Correct.in_context`
allows any common downstream function. A [tiled expansion](../examples/attention/tiled.mlir)
chooses `q % K` instead of `q / G` with integer division. When K and G
both exceed one, query head 1 distinguishes the two. The [counterexample](../examples/attention/tiled.lean)
uses Boolean elements to refute the polymorphic claim.

### Optional `grouped`

After any applicable hoist, this mode removes repeated right operands at
supported products. It splits queries into `[B,K,G,M,D]` for the dot with
`[B,K,D,N]` and merges K and G afterwards. It handles a rank-four batched
dot and the batch-one JAX sequence of squeeze, dot and `transpose [2,0,1,3]`.
[SingleInputs](../StableHLO/GQAInline.lean) and
[SameInputs](../StableHLO/GQADot.lean) prove equality of the two operands
at every contraction index **for equal boundary inputs**. Equal numerical
results require the same evaluator. If the first product changes, the
second can already receive different values through softmax.

```sh
python tools/rewrite_attention.py attention-run/portable/source.stablehlo \
  --mode grouped --allow-same-inputs --inputs attention-run/inputs.npz \
  --backend both --check
```

On the measured host the check exits 4. To retain a differing result for
analysis, explicitly add `--record-differences` and replace `--check` with
`--out grouped-analysis`. The two flags for accepting input equivalence
and recording sample differences are independent.

## Measured CPU results

On AMD EPYC 9654 with JAX 0.8.2 and IREE 3.15.0, all three containers
produced these [same counts](../examples/attention/cpu/comparison.json).
The negative control runs only in the separate experiment.

| Changed elements out of 23,296 | XLA | IREE |
| --- | ---: | ---: |
| Earlier transpose | 0 | 0 |
| Grouped products | 12,501 | 0 |
| Rejected interleaved keys | 9,600 | 9,600 |

XLA kept the transpose on [14 heads](../examples/attention/cpu/xla_source.hlo)
before the rewrite and used [2 heads](../examples/attention/cpu/xla_hoist.hlo)
afterwards. The [grouped HLO](../examples/attention/cpu/xla_grouped.hlo)
uses dot outputs `[2,182,26]` and `[2,182,64]`.

### An exact layout rewrite can still change a compiled decision

The [eight-term control](../tools/replay_roundoff.py) uses two batches,
four query heads, two keys and head width eight. It applies only the
default transpose rewrite. Run it without model weights.

```sh
python tools/replay_roundoff.py --backend both --out roundoff-run
lake env lean roundoff-run/score.lean
python tools/rewrite_attention.py roundoff-run/source.mlir \
  --inputs roundoff-run/inputs.npz --backend both --out roundoff-checked
```

The last command exited 4 on the measured host, leaving no result directory.
The first query is all ones. Its first key begins with `[2²⁴,1,−2²⁴]`,
followed by five zeros. The second key is zero with bias 0.5. Values are
the first two basis vectors, so the largest output component identifies
the selected key.

The [score certificate](../examples/attention/roundoff/score.lean) proves
an exact total of 1. [Two ordered trees](../StableHLO/RoundingOrder.lean)
give different results even without permuting the terms. With binary32
nearest-even rounding at each addition, `(2²⁴ + 1) + (−2²⁴)` rounds the
first sum down and returns 0. In `2²⁴ + (1 − 2²⁴)`, the inner result is
exact and the final result is 1. The proof compares finite values and
excludes overflow. It also proves uniqueness of the numerical value for
a fixed tree.

| [Measured programs](../examples/attention/roundoff/report.json) | Standalone transposed keys, changed elements | First score, source → hoist | Largest component, source → hoist |
| --- | ---: | ---: | ---: |
| StableHLO interpreter | 0 | 0 → 0 | 1 → 1 |
| XLA CPU | 0 | 1 → 0 | **0 → 1** |
| IREE CPU | 0 | 0 → 0 | 1 → 1 |

Each column uses a separate function so diagnostic outputs stay out of
the full graph. The full first output pair changed from approximately
`[0.622459,0.377541]` to `[0.377541,0.622459]` on XLA. The
[source HLO](../examples/attention/roundoff/xla_attention_source.hlo)
contracts key axis 3 and the
[rewritten HLO](../examples/attention/roundoff/xla_attention_hoist.hlo)
contracts axis 2 of the transposed layout. HLO alone does not
identify the machine accumulation trees. Lean's
[layout theorem](../examples/attention/roundoff/hoist.lean) applies to a
common consumer. Recompilation can change that consumer.

### Run inside Qwen2.5

```sh
python -m pip install --only-binary=:all: -r requirements-minilm.txt
python tools/replay_qwen_attention.py --download --backend both \
  --save-inputs --out qwen-attention
site=qwen-attention/attention_26_26
python tools/rewrite_attention.py "$site/source.stablehlo" \
  --inputs "$site/inputs.npz" --backend both --check
```

The [runner](../tools/replay_qwen_attention.py) uses the same
[pinned INT8 ONNX export, prompt, cache directory and file checks](qwen.md)
as the cache experiment. It downloads about 519 MB once. Allow at least
7 GiB RAM for the short default run. `--save-inputs` stores real layer-zero
operands for each static specialization locally. Keep these private.
`--question` replaces the primary text and `--max-new-tokens` changes its
eight-token cap. Use short prompts because the test retains traces.

The adapter keeps 2,568 ONNX nodes across 25 ORT segments and executes
a JAX-exported f32 attention graph at each of the 24 layers. It verifies
the pre-scaled operands and additive bias against the original model. For
isolated measurements it returns the original attention result after
each comparison and checks all 48 caches and logits. For generation each
variant follows its own tokens and cache. This boundary includes softmax,
unlike the [product-only experiment](qwen.md).

| France prompt, 192 calls, 709,632 elements | XLA | IREE |
| --- | ---: | ---: |
| JAX source differs from original ORT | 428,654 | 428,747 |
| Earlier transpose differs from same-backend source | 0 | 0 |
| Grouped products differ from same-backend source | 459,531 | 0 |
| Rejected interleaved keys differ from same-backend source | 294,911 | 294,911 |

The [recorded traces](../examples/attention/qwen.json) agree on “The
capital of France is Paris.” for ORT and both backends' source, hoisted
and grouped plans. The interleaved keys changed the first token from 785
to 285 on both. A separate diagnostic prompt, “What do you think of
music?”, changed the XLA prediction from “As” (2121) to “I” (40) under
grouping. Their logit difference moved from +1.4891 to −0.4111. IREE
kept “As”, while original ORT predicted “I”. This was a selected example
from a small prompt search. It provides no estimate of a failure rate.
