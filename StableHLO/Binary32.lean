import StableHLO.Index

/-!
# A checkable oracle for a single correctly rounded binary32 dot product

Integer units of 2⁻¹⁴⁹ represent each finite input, including subnormals
and signed zeros. Products and their exact sum use units of 2⁻²⁹⁸.
A strict interval between neighboring midpoints proves nearestness over
all finite encodings. This sufficient check covers positive, interior,
non-tie results. It imposes no accumulation scheme on a compiler.
-/

namespace StableHLO.Binary32

/-- A 32-bit word with exponent field below 255. -/
def Finite (w : Nat) : Prop :=
  w < 0x7f800000 ∨ (0x80000000 ≤ w ∧ w < 0xff800000)

instance (w : Nat) : Decidable (Finite w) := by unfold Finite; infer_instance

/-- Magnitude in units of the smallest positive subnormal.
    Argument excludes the sign bit. -/
def magnitude (w : Nat) : Nat :=
  let e := w / 0x800000
  let f := w % 0x800000
  if e = 0 then f else (0x800000 + f) * 2 ^ (e - 1)

/-- Signed value times 2^149 for finite inputs. -/
def units (w : Nat) : Int :=
  if w < 0x80000000 then magnitude w else -(magnitude (w - 0x80000000) : Int)

def scaled (w : Nat) : Int := units w * 2 ^ 149

def dot : List (Nat × Nat) → Int
  | [] => 0
  | (a, b) :: xs => units a * units b + dot xs

private theorem magnitude_bound (w : Nat) :
    magnitude w < 0x800000 * 2 ^ (w / 0x800000) := by
  unfold magnitude
  dsimp only
  split
  next h => rw [h, Nat.pow_zero, Nat.mul_one]; omega
  next h =>
    have pos : 0 < 2 ^ (w / 0x800000 - 1) := Nat.pow_pos (by decide)
    calc
      _ < (0x800000 * 2) * 2 ^ (w / 0x800000 - 1) :=
        Nat.mul_lt_mul_of_pos_right (by omega) pos
      _ = _ := by
        rw [Nat.mul_assoc, Nat.mul_comm 2, ← Nat.pow_succ, show (w / 0x800000 - 1).succ = w / 0x800000 by omega]

theorem magnitude_strict {a b : Nat} (lt : a < b) : magnitude a < magnitude b := by
  have le : a / 0x800000 ≤ b / 0x800000 := Nat.div_le_div_right (Nat.le_of_lt lt)
  by_cases eq : a / 0x800000 = b / 0x800000
  · have smaller : a % 0x800000 < b % 0x800000 := by omega
    unfold magnitude
    dsimp only
    rw [eq]
    split
    · exact smaller
    · exact Nat.mul_lt_mul_of_pos_right (Nat.add_lt_add_left smaller _) (Nat.pow_pos (by decide))
  · have pos : b / 0x800000 ≠ 0 := by omega
    apply Nat.lt_of_lt_of_le (magnitude_bound a)
    calc
      _ ≤ 0x800000 * 2 ^ (b / 0x800000 - 1) :=
        Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by decide) (by omega))
      _ ≤ magnitude b := by
        simp only [magnitude, pos, ↓reduceIte]
        exact Nat.mul_le_mul_right _ (by omega)

theorem scaled_strict {a b : Nat} (lt : a < b) (pos : b < 0x80000000) :
    scaled a < scaled b := by
  apply Int.mul_lt_mul_of_pos_right _ (by decide +kernel)
  simpa only [units, Nat.lt_trans lt pos, pos, ↓reduceIte] using
    Int.ofNat_lt.mpr (magnitude_strict lt)

/-- The candidate is positive and has finite neighbors on both sides.
    In this interval round-to-nearest is independent of the tie rule. -/
def Inside (z : Int) (w : Nat) : Prop :=
  0 < w ∧ w + 1 < 0x7f800000 ∧
  scaled (w - 1) + scaled w < 2 * z ∧ 2 * z < scaled w + scaled (w + 1)

instance (z : Int) (w : Nat) : Decidable (Inside z w) := by unfold Inside; infer_instance

theorem Inside.nearest {z : Int} {w : Nat} (ok : Inside z w) :
    Finite w ∧ ∀ v, Finite v → v ≠ w → (z - scaled w).natAbs < (z - scaled v).natAbs := by
  obtain ⟨pos, bound, lower, upper⟩ := ok
  refine ⟨Or.inl (by omega), ?_⟩
  intro v finite different
  have left : scaled (w - 1) < scaled w := scaled_strict (by omega) (by omega)
  have right : scaled w < scaled (w + 1) := scaled_strict (by omega) (by omega)
  rcases finite with p | n
  · by_cases less : v < w
    · by_cases eq : v = w - 1
      · rw [eq]; omega
      have h : scaled v < scaled (w - 1) := scaled_strict (by omega) (by omega)
      omega
    · by_cases eq : v = w + 1
      · rw [eq]; omega
      have h : scaled (w + 1) < scaled v := scaled_strict (by omega) (by omega)
      omega
  · have h : scaled v ≤ scaled (w - 1) := by
      apply Int.mul_le_mul_of_nonneg_right _ (by decide +kernel)
      rw [units, ite_eq_right (by omega), units, ite_eq_left (by omega)]
      omega
    omega

structure Sample where
  inputs : List (Nat × Nat)
  numerator : Int
  denominator : Nat
  nearest : Nat

namespace Sample

def Valid (s : Sample) : Prop :=
  s.inputs ≠ [] ∧ (∀ p ∈ s.inputs, Finite p.1 ∧ Finite p.2) ∧
  0 < s.denominator ∧ dot s.inputs * s.denominator = s.numerator * 2 ^ 298 ∧
  Inside (dot s.inputs) s.nearest

instance (s : Sample) : Decidable s.Valid := by unfold Valid; infer_instance

/-- Includes a proof of the exact rational sum and the unique optimum
    among all finite binary32 encodings in the common integer scale. -/
def Correct (s : Sample) : Prop :=
  s.Valid ∧ Finite s.nearest ∧ ∀ w, Finite w → w ≠ s.nearest →
    (dot s.inputs - scaled s.nearest).natAbs < (dot s.inputs - scaled w).natAbs

theorem correct (s : Sample) (h : s.Valid) : s.Correct := ⟨h, h.2.2.2.2.nearest⟩

end Sample
end StableHLO.Binary32
