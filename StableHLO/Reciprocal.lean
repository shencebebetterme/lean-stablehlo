import StableHLO.Binary32

/-!
# Certify a binary32 quotient, a reciprocal product, and their integer codes

Represent a positive exact target in units of 2⁻¹⁴⁹ as n/d. A local
midpoint check implies round-to-nearest-even against every finite word.
For negative inputs sign reflection preserves both distance and parity.
The integer quantizer rounds a second time in units of one.
-/

namespace StableHLO.Binary32.Reciprocal

abbrev unit : Int := 2 ^ 149
abbrev sign : Nat := 0x80000000

/-- The exact target value is n/d times the least positive subnormal. -/
def Rounded (n d : Int) (w : Nat) : Prop :=
  0 < d ∧ Finite w ∧ ∀ v, Finite v → v ≠ w →
    (n - d * units w).natAbs < (n - d * units v).natAbs ∨
    ((n - d * units w).natAbs = (n - d * units v).natAbs ∧ w % 2 = 0 ∧ v % 2 = 1)

/-- Sufficient check for positive finite words with two finite neighbors. -/
def Window (n d : Int) (w : Nat) : Prop :=
  0 < d ∧ 0 < w ∧ w + 1 < 0x7f800000 ∧
  d * units (w-1) + d * units w ≤ 2*n ∧ 2*n ≤ d * units w + d * units (w+1) ∧
  (w % 2 = 0 ∨
    (d * units (w-1) + d * units w < 2*n ∧ 2*n < d * units w + d * units (w+1)))

instance (n d : Int) (w : Nat) : Decidable (Window n d w) := by unfold Window; infer_instance

private theorem strict {a b : Nat} (h : a < b) (bound : b < sign) {d : Int} (hd : 0 < d) :
    d * units a < d * units b := by
  apply Int.mul_lt_mul_of_pos_left _ hd
  simp only [units, Nat.lt_trans h bound, bound, ↓reduceIte]
  exact Int.ofNat_lt.mpr (magnitude_strict h)

theorem Window.rounded {n d : Int} {w : Nat} (ok : Window n d w) : Rounded n d w := by
  obtain ⟨hd, pos, limit, lower, upper, parity⟩ := ok
  refine ⟨hd, Or.inl (by omega), ?_⟩
  intro v finite different
  have left : d * units (w-1) < d * units w := strict (by omega) (by unfold sign; omega) hd
  have right : d * units w < d * units (w+1) := strict (by omega) (by unfold sign; omega) hd
  rcases finite with positive | negative
  · by_cases low : v < w
    · by_cases prev : v = w-1
      · subst v; omega
      · have h : d * units v < d * units (w-1) := strict (by omega) (by unfold sign; omega) hd
        omega
    · by_cases next : v = w+1
      · subst v; omega
      · have h : d * units (w+1) < d * units v := strict (by omega) (by unfold sign; omega) hd
        omega
  · have le : d * units v ≤ d * units (w-1) := by
      apply Int.mul_le_mul_of_nonneg_left _ (by omega)
      rw [units, ite_eq_right (by omega), units, ite_eq_left (by omega)]
      omega
    by_cases one : w = 1
    · subst w; omega
    have h : d * units v ≤ d * units 0 := by
      apply Int.mul_le_mul_of_nonneg_left _ (by omega)
      rw [units, ite_eq_right (by omega), units, ite_eq_left (by decide)]
      omega
    have := @strict 0 (w-1) (by omega) (by unfold sign; omega) d hd
    omega

def flip (w : Nat) : Nat := if w < sign then w + sign else w - sign

theorem flip_spec {w : Nat} (h : Finite w) :
    Finite (flip w) ∧ flip (flip w) = w ∧ units (flip w) = - units w ∧ flip w % 2 = w % 2 := by
  unfold Finite at *
  simp only [flip, sign, units]
  by_cases hpos : w < 0x80000000
  · simp only [hpos, ↓reduceIte, ite_eq_right (show ¬w + 0x80000000 < 0x80000000 by omega),
      Nat.add_sub_cancel, true_and]
    omega
  · simp only [hpos, ↓reduceIte, ite_eq_left (show w - 0x80000000 < 0x80000000 by omega)]
    omega

theorem Rounded.flip {n d : Int} {w : Nat} (ok : Rounded n d w) :
    Rounded (-n) d (Reciprocal.flip w) := by
  obtain ⟨fw, _, uw, pw⟩ := flip_spec ok.2.1
  refine ⟨ok.1, fw, ?_⟩
  intro v finite diff
  obtain ⟨fv, twice, uv, pv⟩ := flip_spec finite
  have neq : Reciprocal.flip v ≠ w := fun e => diff (by rw [← e, twice])
  have step := ok.2.2 _ fv neq
  rw [uv, Int.mul_neg] at step
  rw [uw, Int.mul_neg]
  omega

/-- Nearest integer, with even parity required at a half-integer. -/
def Code (w : Nat) (q : Int) : Prop :=
  let gap := 2 * (units w - q*unit).natAbs
  gap < unit.toNat ∨ gap = unit.toNat ∧ q % 2 = 0

instance (w : Nat) (q : Int) : Decidable (Code w q) := by unfold Code; infer_instance

theorem Code.nearest {w : Nat} {q : Int} (ok : Code w q) :
    ∀ v : Int, v ≠ q →
      (units w - q * unit).natAbs < (units w - v * unit).natAbs ∨
      ((units w - q * unit).natAbs = (units w - v * unit).natAbs ∧ q % 2 = 0 ∧ v % 2 = 1) := by
  intro v ne
  simp only [Code, unit] at *
  omega

theorem Code.flip {w : Nat} {q : Int} (finite : Finite w) (ok : Code w q) :
    Code (Reciprocal.flip w) (-q) := by
  unfold Code at *
  rw [(flip_spec finite).2.2.1, Int.neg_mul]
  omega

/-- A concrete row stores positive magnitudes. The theorem covers both signs. -/
structure Sample where
  x : Nat
  d : Nat
  reciprocal : Nat
  quotient : Nat
  product : Nat
  direct : Int
  rewritten : Int
  deriving Repr

namespace Sample

def Valid (s : Sample) : Prop :=
  Finite s.x ∧ Finite s.d ∧ 0 < units s.x ∧ 0 < units s.d ∧
  Window (unit*unit) (units s.d) s.reciprocal ∧
  Window (scaled s.x) (units s.d) s.quotient ∧
  Window (units s.x * units s.reciprocal) unit s.product ∧
  Code s.quotient s.direct ∧ Code s.product s.rewritten ∧
  0 ≤ s.direct ∧ s.direct ≤ 127 ∧ 0 ≤ s.rewritten ∧ s.rewritten ≤ 127

instance (s : Sample) : Decidable s.Valid := by unfold Valid; infer_instance

def Trace (x d inv q p : Nat) (direct rewritten : Int) : Prop :=
  Finite x ∧ Finite d ∧
  Rounded (unit*unit) (units d) inv ∧
  Rounded (scaled x) (units d) q ∧
  Rounded (units x * units inv) unit p ∧
  Code q direct ∧ Code p rewritten ∧
  -127 ≤ direct ∧ direct ≤ 127 ∧ -127 ≤ rewritten ∧ rewritten ≤ 127

def Correct (s : Sample) : Prop :=
  Trace s.x s.d s.reciprocal s.quotient s.product s.direct s.rewritten ∧
  Trace (flip s.x) s.d s.reciprocal (flip s.quotient) (flip s.product) (-s.direct) (-s.rewritten)

theorem correct (s : Sample) (h : s.Valid) : s.Correct := by
  obtain ⟨fx, fd, _, _, r, q, p, a, b, _, _, _, _⟩ := h
  refine ⟨⟨fx, fd, r.rounded, q.rounded, p.rounded, a, b, by omega, by omega, by omega, by omega⟩,
    ⟨(flip_spec fx).1, fd, r.rounded, ?_, ?_, a.flip q.rounded.2.1, b.flip p.rounded.2.1,
      by omega, by omega, by omega, by omega⟩⟩
  · rw [scaled, (flip_spec fx).2.2.1, Int.neg_mul]
    exact q.rounded.flip
  · rw [(flip_spec fx).2.2.1, Int.neg_mul]
    exact p.rounded.flip

end Sample
end StableHLO.Binary32.Reciprocal
