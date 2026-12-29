import Std

/-! Deployment profiles for a [b, C*k] reshape, bias and prefix slice.
The width step is a deployment promise, independent of the export guard. -/
namespace StableHLO.Profile

structure Axis where
  first : Nat
  step : Nat
  steps : Nat

def Axis.value (a : Axis) (i : Nat) := a.first + a.step * i

structure Layout where
  block : Nat
  bias : Nat
  rows : Nat
  deriving DecidableEq

structure Exported where
  maxBatch : Nat
  minBlocks : Nat
  maxBlocks : Nat
  layout : Layout

structure Request where
  source : Exported
  batch : Axis
  width : Axis
  target : Layout

/-- The source [b, C*k] signature and explicit export constraints. -/
abbrev Exported.Guard (e : Exported) (b w : Nat) : Prop :=
  1 ≤ b ∧ b ≤ e.maxBatch ∧ 0 < e.layout.block ∧ e.layout.block ∣ w ∧
  1 ≤ w / e.layout.block ∧ e.minBlocks ≤ w / e.layout.block ∧
  w / e.layout.block ≤ e.maxBlocks

/-- After reshaping, broadcast [1,1,bias] and take [0,rows) on axis 1. -/
abbrev Layout.Valid (l : Layout) (w : Nat) : Prop :=
  0 < l.block ∧ l.block ∣ w ∧ (l.bias = 1 ∨ l.bias = l.block) ∧ l.rows ≤ w / l.block

abbrev Request.Safe (r : Request) (b w : Nat) : Prop :=
  r.source.Guard b w ∧ r.target.Valid w ∧ r.target = r.source.layout

def Request.Preserves (r : Request) : Prop :=
  ∀ i j : Nat, i ≤ r.batch.steps → j ≤ r.width.steps →
    r.Safe (r.batch.value i) (r.width.value j)

abbrev Request.Probes (r : Request) : Prop :=
  r.Safe (r.batch.value 0) (r.width.value 0) ∧
  r.Safe (r.batch.value 0) (r.width.value (min 1 r.width.steps)) ∧
  r.Safe (r.batch.value r.batch.steps) (r.width.value r.width.steps)

theorem Axis.mono {a : Axis} {i j : Nat} (h : i ≤ j) : a.value i ≤ a.value j :=
  Nat.add_le_add_left (Nat.mul_le_mul_left a.step h) _

theorem Axis.aligned {a : Axis} {d j : Nat} (zero : d ∣ a.value 0)
    (next : d ∣ a.value (min 1 a.steps)) (hj : j ≤ a.steps) : d ∣ a.value j := by
  by_cases h : 1 ≤ a.steps
  · rw [Nat.min_eq_left h] at next
    simp [value] at zero next
    have step := Nat.dvd_sub next zero
    rw [Nat.add_sub_cancel_left] at step
    exact Nat.dvd_add zero (Nat.dvd_mul_right_of_dvd step j)
  · have eq : j = 0 := by omega
    rw [eq]
    exact zero

theorem Request.iff_probes (r : Request) : r.Preserves ↔ r.Probes := by
  constructor
  · intro h
    exact ⟨h 0 0 (Nat.zero_le _) (Nat.zero_le _),
      h 0 _ (Nat.zero_le _) (Nat.min_le_right ..), h _ _ (Nat.le_refl _) (Nat.le_refl _)⟩
  · rintro ⟨⟨⟨bLo, _, pos, f, kPos, kLo, _⟩, ⟨_, _, bias, rows⟩, eq⟩,
        ⟨⟨_, _, _, s, _⟩, _⟩, ⟨⟨_, bHi, _, _, _, _, kHi⟩, _⟩⟩ i j hi hj
    have d := Axis.aligned f s hj
    have lo := Nat.div_le_div_right (c := r.source.layout.block)
      (Axis.mono (a := r.width) (Nat.zero_le j))
    rw [eq] at bias rows
    refine ⟨⟨Nat.le_trans bLo (Axis.mono (Nat.zero_le i)), Nat.le_trans (Axis.mono hi) bHi,
      pos, d, Nat.le_trans kPos lo, Nat.le_trans kLo lo,
      Nat.le_trans (Nat.div_le_div_right (Axis.mono hj)) kHi⟩, ?_, eq⟩
    rw [eq]
    exact ⟨pos, d, bias, Nat.le_trans rows lo⟩

abbrev Request.Witness (r : Request) (i j : Nat) : Prop :=
  i ≤ r.batch.steps ∧ j ≤ r.width.steps ∧ ¬ r.Safe (r.batch.value i) (r.width.value j)

theorem Request.reject {r : Request} {i j : Nat} (w : r.Witness i j) : ¬ r.Preserves :=
  fun h => w.2.2 (h i j w.1 w.2.1)

def Layout.inputs (l : Layout) (row col : Nat) : Nat × Nat :=
  (row * l.block + col, if l.bias = 1 then 0 else col)

/-- Reshape preserves element count per batch. Every sliced output reads
the same in-bounds data and bias offsets as the source. -/
theorem Request.inputs {r : Request} (ok : r.Preserves) {i j row col : Nat}
    (hi : i ≤ r.batch.steps) (hj : j ≤ r.width.steps)
    (hr : row < r.target.rows) (hc : col < r.target.block) :
    let w := r.width.value j
    (w / r.target.block) * r.target.block = w ∧
    r.target.inputs row col = r.source.layout.inputs row col ∧
    (r.target.inputs row col).1 < w ∧ (r.target.inputs row col).2 < r.target.bias := by
  obtain ⟨_, ⟨_, d, bias, rows⟩, eq⟩ := ok i j hi hj
  refine ⟨Nat.div_mul_cancel d, congrArg (fun t : Layout => t.inputs row col) eq, ?_, ?_⟩
  · have bound := Nat.mul_le_mul_right r.target.block (Nat.le_trans hr rows)
    rw [Nat.succ_mul, Nat.div_mul_cancel d] at bound
    exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left hc _) bound
  · simp only [Layout.inputs]
    split <;> omega

end StableHLO.Profile
