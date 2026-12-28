import StableHLO.Index

/-!
# Keeping truncation and explicit broadcast axes in a signed reciprocal product

Replacing `(1 sdiv d) * x` with `x sdiv d` can change the result. The cheaper
factor below removes the divide while preserving the intermediate truncation.
Multiplication remains a word operation. The theorem does not evaluate x/d.
-/

namespace StableHLO.DivMul
variable {w : Nat}

/-- Two equality tests, boolean or, and a select in the same signed width. -/
def factor (d : BitVec w) : BitVec w :=
  if d = 1#w ∨ d = -1#w then d else 0#w

theorem truncation (width : 1 < w) (d : BitVec w) (nz : d ≠ 0#w) :
    (1#w).sdiv d = factor d := by
  unfold factor
  split
  · rename_i unit
    rcases unit with rfl | rfl
    · exact BitVec.sdiv_one
    · apply BitVec.eq_of_toInt_eq
      have pos := BitVec.ne_intMin_of_msb_eq_false (show 0 < w by omega)
        (show (1#w).msb = false by simp; omega)
      rw [BitVec.toInt_sdiv_of_ne_or_ne _ _ (.inl pos), BitVec.toInt_neg_of_ne_intMin pos,
        BitVec.toInt_one width]
      decide
  · rename_i other
    have large : 1 < d.toInt.natAbs := by
      apply Classical.byContradiction
      intro h
      have small : d.toInt = 0 ∨ d.toInt = 1 ∨ d.toInt = -1 := by omega
      have cast : d = 0#w ∨ d = 1#w ∨ d = -1#w := by
        rw [← BitVec.ofInt_toInt (x := d)]
        rcases small with h | h | h <;> simp [h, BitVec.ofInt_neg]
      exact cast.elim nz other
    apply BitVec.eq_of_toInt_eq
    rw [BitVec.toInt_sdiv_of_ne_or_ne _ _ (.inr (fun h => other (.inr h))),
      BitVec.toInt_one width, BitVec.toInt_zero]
    exact Int.tdiv_eq_zero_iff_natAbs_lt_or_eq_zero.mpr (.inl large)

/-- The result has the original full shape `t`, including singleton axes
    contributed by the constant one. Both operands use their original
    broadcast maps. The statement also holds for empty output index spaces. -/
theorem preserve {a b t : Shape} (width : 1 < w)
    (x : Tensor a (BitVec w)) (d : Tensor b (BitVec w))
    (ix : Index t → Index a) (idiv : Index t → Index b)
    (nz : ∀ i, d (idiv i) ≠ 0#w) :
    (fun i => (1#w).sdiv (d (idiv i)) * x (ix i)) =
    (fun i => factor (d (idiv i)) * x (ix i)) := by
  funext i
  rw [truncation width _ (nz i)]

/-- For a nonzero non-unit divisor, the forced direct divide changes
    every numerator whose magnitude reaches the divisor magnitude.
    Avoid the exceptional signed quotient INT_MIN / -1 by construction. -/
theorem rejected (width : 1 < w) (x d : BitVec w) (large : 1 < d.toInt.natAbs) :
    (1#w).sdiv d * x ≠ x.sdiv d ↔ d.toInt.natAbs ≤ x.toInt.natAbs := by
  have ne : d ≠ -1#w := by
    intro h
    rw [h, BitVec.toInt_neg_eq_of_msb (by simp; omega), BitVec.toInt_one width] at large
    omega
  have zero : (1#w).sdiv d = 0#w := by
    apply BitVec.eq_of_toInt_eq
    rw [BitVec.toInt_sdiv_of_ne_or_ne _ _ (.inr ne), BitVec.toInt_one width,
      BitVec.toInt_zero]
    exact Int.tdiv_eq_zero_iff_natAbs_lt_or_eq_zero.mpr (.inl large)
  rw [zero, BitVec.zero_mul, ne_comm, ne_eq, ← BitVec.toInt_inj,
    BitVec.toInt_sdiv_of_ne_or_ne _ _ (.inr ne), BitVec.toInt_zero,
    Int.tdiv_eq_zero_iff_natAbs_lt_or_eq_zero]
  omega

end StableHLO.DivMul
