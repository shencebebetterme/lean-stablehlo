import StableHLO.Binary32
import StableHLO.Reduction

/-!
# Identical ordered inputs can have different binary32 reductions

Evaluate the existing ordered reduction schedules using finite binary32
addition, without the associativity premise of a Reduction.Reducer.
Distances use the same integer scale 2⁻²⁹⁸ as the exact dot oracle.
No claim about which schedule a particular backend selects is needed.
-/

namespace StableHLO.Binary32
open Reduction

/-- A nearest finite value with an even low bit on a tie. We compare
    numerical values, so equal zeros need not have identical signs. -/
def NearestEven (z : Int) (w : Nat) : Prop :=
  Finite w ∧ ∀ v, Finite v → scaled v ≠ scaled w →
    (z - scaled w).natAbs < (z - scaled v).natAbs ∨
    ((z - scaled w).natAbs = (z - scaled v).natAbs ∧ w % 2 = 0 ∧ v % 2 = 1)

theorem NearestEven.unique {z : Int} {a b : Nat}
    (ha : NearestEven z a) (hb : NearestEven z b) : scaled a = scaled b := by
  apply Classical.byContradiction
  intro different
  have left := ha.2 b hb.1 (Ne.symm different)
  have right := hb.2 a ha.1 different
  omega

theorem NearestEven.of_eq {z : Int} {w : Nat} (finite : Finite w) (eq : z = scaled w) :
    NearestEven z w := by
  refine ⟨finite, ?_⟩
  intro v _ different
  left
  omega

/-- At the midpoint between adjacent nonnegative encodings, an even
    lower word beats its odd successor and every other finite value. -/
theorem NearestEven.midpoint {z : Int} {w : Nat}
    (bound : w + 1 < 0x7f800000) (even : w % 2 = 0)
    (mid : 2 * z = scaled w + scaled (w + 1)) : NearestEven z w := by
  refine ⟨Or.inl (by omega), ?_⟩
  intro v valid different
  have step : scaled w < scaled (w + 1) := scaled_strict (by omega) (by omega)
  rcases valid with positive | negative
  · by_cases low : v < w
    · have h := scaled_strict low (by omega)
      left
      omega
    by_cases same : v = w
    · exact False.elim (different (congrArg scaled same))
    by_cases next : v = w + 1
    · subst v
      right
      omega
    have h : scaled (w + 1) < scaled v := scaled_strict (by omega) (by omega)
    left
    omega
  · have h : scaled v ≤ scaled w := by
      apply Int.mul_le_mul_of_nonneg_right _ (by decide +kernel)
      rw [units, ite_eq_right (by omega), units, ite_eq_left (by omega)]
      omega
    left
    omega

theorem Finite.bounds {w : Nat} (h : Finite w) :
    scaled 0xff7fffff ≤ scaled w ∧ scaled w ≤ scaled 0x7f7fffff := by
  have bound {v : Nat} (le : v ≤ 0x7f7fffff) : magnitude v ≤ magnitude 0x7f7fffff := by
    rcases Nat.lt_or_eq_of_le le with lt | eq
    · exact Nat.le_of_lt (magnitude_strict lt)
    · subst v
      exact Nat.le_refl _
  have signed : units 0xff7fffff ≤ units w ∧ units w ≤ units 0x7f7fffff := by
    change -(magnitude 0x7f7fffff : Int) ≤ units w ∧ units w ≤ (magnitude 0x7f7fffff : Int)
    rcases h with pos | neg
    · have limit := bound (v := w) (by omega)
      rw [units, ite_eq_left (by omega)]
      omega
    · have limit := bound (v := w - 0x80000000) (by omega)
      rw [units, ite_eq_right (by omega)]
      omega
  exact ⟨Int.mul_le_mul_of_nonneg_right signed.1 (by decide +kernel),
    Int.mul_le_mul_of_nonneg_right signed.2 (by decide +kernel)⟩

/-- The sum must stay in finite range. The relation leaves NaNs, infinities
    and overflow outside the model. -/
def RoundedAdd (a b c : Nat) : Prop :=
  let z := scaled a + scaled b
  Finite a ∧ Finite b ∧ scaled 0xff7fffff ≤ z ∧ z ≤ scaled 0x7f7fffff ∧ NearestEven z c

theorem RoundedAdd.of_eq {a b c : Nat}
    (exactSum : Finite a ∧ Finite b ∧ Finite c ∧ scaled a + scaled b = scaled c) :
    RoundedAdd a b c := by
  obtain ⟨fa, fb, fc, eq⟩ := exactSum
  unfold RoundedAdd
  dsimp only
  rw [eq]
  exact ⟨fa, fb, fc.bounds.1, fc.bounds.2, .of_eq fc rfl⟩

inductive RoundedSum : Schedule Nat → Nat → Prop where
  | seed : RoundedSum .seed 0
  | leaf {x} : Finite x → RoundedSum (.value x) x
  | merge {l r a b c} : RoundedSum l a → RoundedSum r b →
      RoundedAdd a b c → RoundedSum (.branch l r) c

theorem RoundedSum.finite {t : Schedule Nat} {x : Nat} (hx : RoundedSum t x) : Finite x := by
  cases hx with
  | seed => decide +kernel
  | leaf h => exact h
  | merge _ _ add => exact add.2.2.2.2.1

theorem RoundedSum.unique {t : Schedule Nat} {x y : Nat}
    (hx : RoundedSum t x) (hy : RoundedSum t y) : scaled x = scaled y := by
  induction hx generalizing y with
  | seed => cases hy; rfl
  | leaf => cases hy; rfl
  | merge l r add ihl ihr =>
    cases hy with
    | merge l' r' add' =>
      have eq := add.2.2.2.2
      rw [ihl l', ihr r'] at eq
      exact eq.unique add'.2.2.2.2

namespace Cancellation

/-- Products of 1 with [2²⁴, 1, −2²⁴], padded by zeros. -/
def terms (padding : Nat) := [0x4b800000, 0x3f800000, 0xcb800000] ++ List.replicate padding 0

private theorem zeros (n : Nat) : RoundedSum (.ordered (List.replicate n 0)) 0 := by
  induction n with
  | zero => exact .seed
  | succ n ih =>
    rw [List.replicate_succ]
    exact .merge (.leaf (by decide +kernel)) ih
      (.of_eq (by decide +kernel))

/-- Reassociation alone suffices. The two trees have identical leaf order.
    The left tree rounds 2²⁴+1 to 2²⁴. The right tree represents 1−2²⁴
    exactly, and its final sum is 1. -/
theorem schedules (padding : Nat) :
    ∃ l r : Schedule Nat, l.inputs = terms padding ∧ r.inputs = terms padding ∧
      RoundedSum l 0 ∧ RoundedSum r 0x3f800000 ∧ scaled 0 ≠ scaled 0x3f800000 := by
  let a : Schedule Nat := .value 0x4b800000
  let b : Schedule Nat := .value 0x3f800000
  let c : Schedule Nat := .value 0xcb800000
  let tail := Schedule.ordered (List.replicate padding 0)
  have ha : RoundedSum a 0x4b800000 := .leaf (by decide +kernel)
  have hb : RoundedSum b 0x3f800000 := .leaf (by decide +kernel)
  have hc : RoundedSum c 0xcb800000 := .leaf (by decide +kernel)
  have ab : RoundedSum (.branch a b) 0x4b800000 := .merge ha hb
    ⟨by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel,
     .midpoint (by decide +kernel) (by decide +kernel) (by decide +kernel)⟩
  have bc : RoundedSum (.branch b c) 0xcb7fffff := .merge hb hc
    (.of_eq (by decide +kernel))
  have left : RoundedSum (.branch (.branch a b) c) 0 := .merge ab hc
    (.of_eq (by decide +kernel))
  have right : RoundedSum (.branch a (.branch b c)) 0x3f800000 := .merge ha bc
    (.of_eq (by decide +kernel))
  refine ⟨.branch (.branch (.branch a b) c) tail, .branch (.branch a (.branch b c)) tail,
    ?_, ?_, .merge left (zeros padding) ?_, .merge right (zeros padding) ?_, by decide +kernel⟩
  · simp [Schedule.inputs, tail, a, b, c, terms]
  · simp [Schedule.inputs, tail, a, b, c, terms]
  · exact .of_eq (by decide +kernel)
  · exact .of_eq (by decide +kernel)

end Cancellation
end StableHLO.Binary32
