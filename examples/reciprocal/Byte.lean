import StableHLO.Reciprocal
import StableHLO.ProjectionDelta
open StableHLO.Binary32.Reciprocal StableHLO.Projection

def magnitude : Sample := ⟨0x3e1c0000, 0x3b1d3a75, 0x43d06906, 0x427e0000, 0x427dffff, 64, 63⟩

theorem checked :
    Sample.Trace 0xbe1c0000 0x3b1d3a75 0x43d06906 0xc27e0000 0xc27dffff (-64) (-63) ∧
    ∀ {k : Nat} (u : Fin k → UInt8) (z : UInt8) (w v : Row k) (i : Fin k),
      (∀ j, j ≠ i → v j = w j) → (w i).toInt = -64 → (v i).toInt = -63 →
      affine u z v - affine u z w = (u i).toNat - (z.toNat : Int) := by
  refine ⟨(magnitude.correct (by decide +kernel)).2, ?_⟩
  intro k u z w v i same before after
  rw [weight_delta _ _ _ _ _ same, before, after, show (-63 : Int) - (-64) = 1 by decide, Int.mul_one]

#print axioms checked
