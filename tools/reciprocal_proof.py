"""Emit finite binary32 midpoint certificates for observed reciprocal differences."""

from collections import Counter

import numpy as np

from check_mlir import require
from proof_gate import require_kernel


def bits(value):
    return int(np.float32(value).view(np.uint32))


def value(word):
    return np.array(word, np.uint32).view(np.float32)[()]


def record(x, d):
    """Propose rounded values. Lean independently validates every suggested encoding."""
    x, d = np.float32(abs(x)), np.float32(d)
    require(x > 0 and d > 0 and np.isfinite(x) and np.isfinite(d), "expected finite positive magnitudes")
    r = np.float32(1) / d
    a, b = x / d, x * r
    return bits(x), bits(d), bits(r), bits(a), bits(b), int(np.rint(a)), int(np.rint(b))


def literal(row):
    return "⟨" + ", ".join([*(f"0x{int(w):08x}" for w in row[:5]), *(str(int(q)) for q in row[5:])]) + "⟩"


def compile_proof(text):
    require_kernel(text, "checked")
    return text


def weights_proof(changes):
    grouped = Counter()
    for event in changes:
        row = record(value(event["bf16"] << 16), value(event["scale"]))
        sign = -1 if event["bf16"] >= 32768 else 1
        require((sign * row[5], sign * row[6]) == (event["original"], event["alternate"]),
                "disputed weight differs from the signed certificate")
        grouped[row] += 1
    require(len(changes) == 102 and len(grouped) == 18, "unexpected BF16 witness count")
    body = ",\n   ".join(f"({n}, {literal(row)})" for row, n in sorted(grouped.items()))
    return compile_proof(f"""import StableHLO.Reciprocal
open StableHLO.Binary32.Reciprocal

/- One row per pair of positive magnitudes. Sample.Correct covers both signs.
   The capture checks the multiplicities and positions against the actual files. -/
def rows : List (Nat × Sample) :=
  [{body}]

theorem checked :
    rows.length = 18 ∧ (rows.map Prod.fst).sum = 102 ∧
    ∀ p ∈ rows, 0 < p.1 ∧ p.2.Correct ∧ p.2.direct ≠ p.2.rewritten := by
  have evidence : rows.length = 18 ∧ (rows.map Prod.fst).sum = 102 ∧
      ∀ p ∈ rows, 0 < p.1 ∧ p.2.Valid ∧ p.2.direct ≠ p.2.rewritten := by decide +kernel
  refine ⟨evidence.1, evidence.2.1, ?_⟩
  intro p hp
  obtain ⟨pos, ok, diff⟩ := evidence.2.2 p hp
  exact ⟨pos, p.2.correct ok, diff⟩

#print axioms checked
""")


def activation_proof(x, d, z, direct, reciprocal):
    row = record(x, d)
    require(float(x) > 0 and int(z) + row[5] == direct and int(z) + row[6] == reciprocal and direct != reciprocal,
            "expected a positive activation with different unsaturated output bytes")
    return compile_proof(f"""import StableHLO.Reciprocal
open StableHLO.Binary32.Reciprocal

def sample : Sample := {literal(row)}

theorem checked : sample.Correct ∧ sample.direct + {int(z)} = {int(direct)} ∧
    sample.rewritten + {int(z)} = {int(reciprocal)} ∧ sample.direct ≠ sample.rewritten :=
  ⟨sample.correct (by decide +kernel), by decide +kernel⟩

#print axioms checked
""")


def byte_proof(event):
    """Specialize the weight delta theorem to one negative BF16 witness."""
    row = record(value(event["bf16"] << 16), value(event["scale"]))
    require(event["bf16"] >= 32768 and (-row[5], -row[6]) == (event["original"], event["alternate"])
            and row[5] == row[6] + 1, "expected a negative coefficient increasing by one")
    words = [row[i] + (0x80000000 if i in (0, 3, 4) else 0) for i in range(5)]
    trace = " ".join(f"0x{int(w):08x}" for w in words)
    return compile_proof(f"""import StableHLO.Reciprocal
import StableHLO.ProjectionDelta
open StableHLO.Binary32.Reciprocal StableHLO.Projection

def magnitude : Sample := {literal(row)}

theorem checked :
    Sample.Trace {trace} (-{row[5]}) (-{row[6]}) ∧
    ∀ {{k : Nat}} (u : Fin k → UInt8) (z : UInt8) (w v : Row k) (i : Fin k),
      (∀ j, j ≠ i → v j = w j) → (w i).toInt = -{row[5]} → (v i).toInt = -{row[6]} →
      affine u z v - affine u z w = (u i).toNat - (z.toNat : Int) := by
  refine ⟨(magnitude.correct (by decide +kernel)).2, ?_⟩
  intro k u z w v i same before after
  rw [weight_delta _ _ _ _ _ same, before, after, show (-{row[6]} : Int) - (-{row[5]}) = 1 by decide, Int.mul_one]

#print axioms checked
""")
