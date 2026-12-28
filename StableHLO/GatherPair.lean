import StableHLO.GatherBuffer

/-!
# Optional local lowering check for adjacent signed-word partial sums

A signed StableHLO dot uses bytes centered at 128. A backend may instead
consume raw unsigned activations and change the column-sum correction.
Narrowing two products to a signed word can have radically different
preconditions in these two implementations. This check is local to the
pair before correction. A backend's pairing and all later arithmetic
remain explicit assumptions.
-/

namespace StableHLO.Gather

inductive Lanes
  | raw
  | centered
  deriving DecidableEq

namespace Lanes

def zero : Lanes → Int
  | .raw => 0
  | .centered => 128

def pair (m : Lanes) (a b : Int8) (x y : UInt8) : Int :=
  ((x.toNat : Int) - m.zero) * a.toInt + ((y.toNat : Int) - m.zero) * b.toInt

def Fits (t : Int) := -32768 ≤ t ∧ t ≤ 32767

def probe : Lanes → UInt8
  | .raw => 255
  | .centered => 0

/-- Scan a pair without enumerating 65,536 pairs of activation bytes. -/
@[inline] def safe (m : Lanes) (a b : Int8) : Bool :=
  match m with
  | .raw => decide (-128 ≤ a.toInt + b.toInt ∧ a.toInt + b.toInt ≤ 128)
  | .centered => decide (a.toInt ≠ -128 ∨ b.toInt ≠ -128)

private theorem between (c w : Int) (x : UInt8) :
    (0-c)*w ≤ (x.toNat-c)*w ∧ (x.toNat-c)*w ≤ (255-c)*w ∨
    (255-c)*w ≤ (x.toNat-c)*w ∧ (x.toNat-c)*w ≤ (0-c)*w := by
  have := x.toNat_lt
  by_cases h : 0 ≤ w
  · exact .inl ⟨Int.mul_le_mul_of_nonneg_right (by omega) h, Int.mul_le_mul_of_nonneg_right (by omega) h⟩
  · exact .inr ⟨Int.mul_le_mul_of_nonpos_right (by omega) (by omega),
      Int.mul_le_mul_of_nonpos_right (by omega) (by omega)⟩

private theorem covers (c a b : Int)
    (h00 : Fits ((0-c)*a + (0-c)*b)) (h01 : Fits ((0-c)*a + (255-c)*b))
    (h10 : Fits ((255-c)*a + (0-c)*b)) (h11 : Fits ((255-c)*a + (255-c)*b))
    (x y : UInt8) : Fits ((x.toNat-c)*a + (y.toNat-c)*b) := by
  have := between c a x
  have := between c b y
  unfold Fits at *
  omega

theorem safe_iff (m : Lanes) (a b : Int8) :
    m.safe a b = true ↔ ∀ x y, Fits (m.pair a b x y) := by
  have a0 : -128 ≤ a.toInt := a.le_toInt
  have b0 : -128 ≤ b.toInt := b.le_toInt
  have a1 : a.toInt ≤ 127 := a.toInt_le
  have b1 : b.toInt ≤ 127 := b.toInt_le
  constructor
  · intro ok x y
    apply covers
    all_goals
      cases m <;> simp only [safe, decide_eq_true_eq, zero, Fits] at * <;> omega
  · intro h
    have corner := h m.probe m.probe
    have hi : ((255 : UInt8).toNat : Int) = 255 := by decide +kernel
    have lo : ((0 : UInt8).toNat : Int) = 0 := by decide +kernel
    cases m <;> simp only [safe, decide_eq_true_eq, pair, Fits, probe, zero, hi, lo] at corner ⊢ <;> omega

/-- Every rejected pair has a concrete activation witness at one endpoint. -/
theorem witness (m : Lanes) (a b : Int8) (bad : m.safe a b = false) :
    ¬ Fits (m.pair a b m.probe m.probe) := by
  have a0 : -128 ≤ a.toInt := a.le_toInt
  have b0 : -128 ≤ b.toInt := b.le_toInt
  have hi : ((255 : UInt8).toNat : Int) = 255 := by decide +kernel
  have lo : ((0 : UInt8).toNat : Int) = 0 := by decide +kernel
  cases m <;> simp only [safe, decide_eq_false_iff_not, pair, Fits, probe, zero, hi, lo] at bad ⊢ <;> omega

end Lanes

namespace Request

def scan (r : Request) (m : Lanes) (bank : ByteArray) : Bool :=
  decide (r.depth % 2 = 0 ∧ bank.size = r.widths.sum * r.depth) &&
  countDown (fun row =>
    countDown (fun i =>
      let j := row * r.depth + 2*i
      m.safe (readByte bank j).toInt8 (readByte bank (j+1)).toInt8) (r.depth / 2)) r.widths.sum

def RowsFit (r : Request) (m : Lanes) (bank : ByteArray) : Prop :=
  (r.depth % 2 = 0 ∧ bank.size = r.widths.sum * r.depth) ∧
  ∀ row < r.widths.sum, ∀ i < r.depth / 2,
    let j := row * r.depth + 2*i
    ∀ x y, Lanes.Fits (m.pair (readByte bank j).toInt8 (readByte bank (j+1)).toInt8 x y)

theorem scan_iff (r : Request) (m : Lanes) (bank : ByteArray) :
    r.scan m bank = true ↔ r.RowsFit m bank := by
  simp only [scan, RowsFit, Bool.and_eq_true, decide_eq_true_eq, countDown_eq, Lanes.safe_iff]

theorem RowsFit.in_bounds {r : Request} {m : Lanes} {bank : ByteArray}
    (ok : r.RowsFit m bank) (row i : Nat) (rlt : row < r.widths.sum) (ilt : i < r.depth / 2) :
    row * r.depth + 2*i + 1 < bank.size := by
  have le := Nat.mul_le_mul_right r.depth rlt
  rw [Nat.succ_mul] at le
  have := ok.1.2
  omega

def Guarded (r : Request) (m : Lanes) : Prop :=
  r.Correct ∧ ∀ bank, r.scan m bank = true ↔ r.RowsFit m bank

theorem guarded (r : Request) (m : Lanes) (formed : r.Formed) : r.Guarded m :=
  ⟨r.correct formed, r.scan_iff m⟩

end Request
end StableHLO.Gather
