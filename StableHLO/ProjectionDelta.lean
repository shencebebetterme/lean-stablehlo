import StableHLO.Projection

/-!
# One-byte interventions on an affine projection

A single coefficient changes one column for each token. A single
activation changes one token across columns. The zero point is held fixed.
`Projection.affine_exact` supplies the i32 implementation conditions.
-/

namespace StableHLO.Projection
open Reduction
variable {d : Nat}

private theorem term_delta (i : Fin d) (a b : Fin d → Int)
    (same : ∀ j, j ≠ i → b j = a j) :
    Sum.add.fold (List.ofFn b) - Sum.add.fold (List.ofFn a) = b i - a i := by
  induction d with
  | zero => exact Fin.elim0 i
  | succ d ih =>
    cases i using Fin.cases with
    | zero =>
      have rest : (fun j : Fin d => b j.succ) = (fun j => a j.succ) :=
        funext fun j => same _ (Fin.succ_ne_zero j)
      simp only [Reducer.fold, Sum.add, List.ofFn_succ, List.foldr_cons, rest]
      omega
    | succ i =>
      have head := same 0 (Fin.succ_ne_zero i).symm
      have tail := ih i (fun j => a j.succ) (fun j => b j.succ)
        (fun j h => same j.succ (by simpa using h))
      simp only [Reducer.fold, Sum.add, List.ofFn_succ, List.foldr_cons] at tail ⊢
      omega

/-- One coefficient differs at reduction index i in this output channel. -/
theorem weight_delta (u : Fin d → UInt8) (z : UInt8) (w v : Row d) (i : Fin d)
    (same : ∀ j, j ≠ i → v j = w j) :
    affine u z v - affine u z w =
    ((u i).toNat - (z.toNat : Int)) * ((v i).toInt - (w i).toInt) := by
  rw [Int.mul_sub]
  apply term_delta i
  intro j hj
  rw [same j hj]

/-- One activation differs at reduction index i in this token. -/
theorem activation_delta (u v : Fin d → UInt8) (z : UInt8) (w : Row d) (i : Fin d)
    (same : ∀ j, j ≠ i → v j = u j) :
    affine v z w - affine u z w =
    ((v i).toNat - ((u i).toNat : Int)) * (w i).toInt := by
  unfold affine
  rw [term_delta i _ _ (fun j h => by rw [same j h]), ← Int.sub_mul]
  congr 1
  omega

end StableHLO.Projection
