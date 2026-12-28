import StableHLO.GatherPair

/-!
# Lowering a projection to explicit signed-word partial sums

The two stride-2 slices select even and odd K lanes. Widening and two
i32 multiplies precede the clamp and round trip through i16. A zero-seeded
i32 reduction and the raw zero-point correction complete one output lane.
-/

namespace StableHLO.Gather
open Projection Reduction

namespace Narrow

variable {d : Nat}

def clip (v : Int) : Int := max (-32768) (min 32767 v)

def mul (x : UInt8) (w : Int8) : Int := Sum.store32 (x.toNat * w.toInt)

def madd (x y : UInt8) (a b : Int8) : Int :=
  Sum.store32 (mul x a + mul y b)

def partialSum (x y : UInt8) (a b : Int8) : Int :=
  (Int16.ofInt (clip (madd x y a b))).toInt

private theorem small (x z : UInt8) (w : Int8) :
    (((x.toNat : Int) - z.toNat) * w.toInt).natAbs ≤ 32640 := by
  have := x.toNat_lt
  have := z.toNat_lt
  rw [Int.natAbs_mul]
  exact Nat.mul_le_mul (show ((x.toNat : Int) - z.toNat).natAbs ≤ 255 by omega) (byte_abs w)

theorem mul_exact (x : UInt8) (w : Int8) :
    mul x w = x.toNat * w.toInt ∧ (mul x w).natAbs ≤ 32640 := by
  have h := small x 0 w
  have z : ((0 : UInt8).toNat : Int) = 0 := rfl
  rw [z, Int.sub_zero] at h
  have eq : mul x w = x.toNat * w.toInt := Int32.toInt_ofInt_of_le (by omega) (by omega)
  exact ⟨eq, eq.symm ▸ h⟩

theorem madd_exact (x y : UInt8) (a b : Int8) : madd x y a b = Lanes.raw.pair a b x y := by
  obtain ⟨l, hl⟩ := mul_exact x a
  obtain ⟨r, hr⟩ := mul_exact y b
  have eq : madd x y a b = mul x a + mul y b := Int32.toInt_ofInt_of_le (by omega) (by omega)
  simp only [eq, l, r, Lanes.pair, Lanes.zero, Int.sub_zero]

theorem clip_fits (v : Int) : Lanes.Fits (clip v) := by
  unfold Lanes.Fits clip
  omega

theorem partial_eq (x y : UInt8) (a b : Int8) :
    partialSum x y a b = clip (Lanes.raw.pair a b x y) := by
  rw [partialSum, madd_exact]
  have h := clip_fits (Lanes.raw.pair a b x y)
  unfold Lanes.Fits at h
  exact Int16.toInt_ofInt_of_le (by omega) (by omega)

def left (i : Fin (d / 2)) : Fin d := ⟨2 * i.val, by omega⟩
def right (i : Fin (d / 2)) : Fin d := ⟨2 * i.val + 1, by omega⟩

def word (x : Fin d → UInt8) (w : Row d) (i : Fin (d / 2)) : Int :=
  partialSum (x (left i)) (x (right i)) (w (left i)) (w (right i))

def leaves (x : Fin d → UInt8) (w : Row d) : List Int := List.ofFn (word x w)

def ideal (x : Fin d → UInt8) (z : UInt8) (w : Row d) : Int :=
  (leaves x w).sum - (z.toNat : Int) * columnSum w

def execute (z : UInt8) (terms : Schedule Int) (total : Int) : Int :=
  Sum.store32 (terms.machine Sum.add Sum.store32 - Sum.store32 (z.toNat * total))

private theorem interleave (n : Nat) (f : Nat → Int) :
    (List.ofFn fun i : Fin n => f (2*i.val) + f (2*i.val+1)).sum =
    (List.ofFn fun j : Fin (2*n) => f j.val).sum := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [Nat.mul_succ, List.ofFn_add (n := n) (m := 1), List.ofFn_add (n := 2*n) (m := 2)]
    simp [List.sum_append, ih, List.ofFn_succ]

theorem unpair (even : d % 2 = 0) (f : Fin d → Int) :
    (List.ofFn fun i : Fin (d/2) => f (left i) + f (right i)).sum = (List.ofFn f).sum := by
  let g := fun j => if h : j < d then f ⟨j, h⟩ else 0
  have step := interleave (d/2) g
  rw [show 2*(d/2) = d by omega] at step
  have l (i : Fin (d/2)) : g (2*i.val) = f (left i) := by simp [g, left, show 2*i.val < d by omega]
  have r (i : Fin (d/2)) : g (2*i.val+1) = f (right i) := by simp [g, right, show 2*i.val+1 < d by omega]
  have h (i : Fin d) : g i.val = f i := by simp [g]
  simpa only [l, r, h] using step

theorem sum_mul (z : Int) (f : Fin d → Int) :
    (List.ofFn fun i => z * f i).sum = z * (List.ofFn f).sum := by
  induction d with
  | zero => simp
  | succ n ih =>
    rw [List.ofFn_succ, List.ofFn_succ, List.sum_cons, List.sum_cons, Int.mul_add]
    rw [ih (fun i => f i.succ)]

theorem sum_sub (f g : Fin d → Int) :
    (List.ofFn fun i => f i - g i).sum = (List.ofFn f).sum - (List.ofFn g).sum := by
  induction d with
  | zero => simp
  | succ n ih =>
    rw [List.ofFn_succ, List.ofFn_succ, List.ofFn_succ, List.sum_cons, List.sum_cons, List.sum_cons]
    rw [ih (fun i => f i.succ) (fun i => g i.succ)]
    omega

def correction (z : UInt8) (w : Row d) (i : Fin (d/2)) : Int :=
  z.toNat * (w (left i)).toInt + z.toNat * (w (right i)).toInt

theorem correction_sum (even : d % 2 = 0) (z : UInt8) (w : Row d) :
    (List.ofFn (correction z w)).sum = z.toNat * columnSum w := by
  unfold correction
  rw [unpair even (fun i => z.toNat * (w i).toInt), sum_mul]
  rfl

theorem corrected (even : d % 2 = 0) (x : Fin d → UInt8) (z : UInt8) (w : Row d) :
    ideal x z w = (List.ofFn fun i => word x w i - correction z w i).sum := by
  rw [sum_sub, correction_sum even]
  rfl

/-- Clamping the raw partial moves the corrected value between the
    corrected exact dot and the value obtained from a zero raw dot. -/
theorem word_bound (x y z : UInt8) (a b : Int8) :
    (partialSum x y a b - (z.toNat * a.toInt + z.toNat * b.toInt)).natAbs ≤ 65280 := by
  have lx := small x z a
  have ry := small y z b
  have l0 := (mul_exact z a)
  have r0 := (mul_exact z b)
  rw [Int.sub_mul] at lx ry
  rw [partial_eq]
  simp only [clip, Lanes.pair, Lanes.zero, Int.sub_zero]
  omega

theorem sum_bound (f : Fin d → Int) (h : ∀ i, (f i).natAbs ≤ 65280) :
    (List.ofFn f).sum.natAbs ≤ 65280 * d := by
  induction d with
  | zero => simp
  | succ n ih =>
    have recStep := ih (fun i => f i.succ) (fun _ => h _)
    have := h 0
    rw [List.ofFn_succ, List.sum_cons]
    omega

theorem ideal_bound (x : Fin d → UInt8) (z : UInt8) (w : Row d) (even : d % 2 = 0) :
    (ideal x z w).natAbs ≤ 65280 * (d/2) := by
  rw [corrected even]
  exact sum_bound _ (fun _ => word_bound _ _ _ _ _)

/-- The compiled reduction is exact before the separate zero-point correction,
    even on a bank with clipping. -/
theorem schedule (t : Schedule Int) (low : ∀ y ∈ t.inputs, y.natAbs ≤ 32768)
    (cap : t.inputs.length ≤ 32767) :
    t.Exact Sum.add Sum.store32 ∧ (t.eval Sum.add).natAbs ≤ 32768 * t.inputs.length := by
  induction t with
  | seed => simp [Schedule.Exact, Schedule.inputs, Schedule.eval, Sum.add, Sum.store32]
  | value x =>
    have h := low x (by simp [Schedule.inputs])
    exact ⟨Int32.toInt_ofInt_of_le (by omega) (by omega), by simpa [Schedule.inputs, Schedule.eval]⟩
  | branch l r il ir =>
    rw [Schedule.inputs, List.length_append] at cap
    obtain ⟨el, hl⟩ := il (fun x hx => low x (List.mem_append_left _ hx)) (by omega)
    obtain ⟨er, hr⟩ := ir (fun x hx => low x (List.mem_append_right _ hx)) (by omega)
    have total : (l.eval Sum.add + r.eval Sum.add).natAbs ≤ 32768 * (l.inputs.length + r.inputs.length) := by
      omega
    refine ⟨⟨el, er, ?_⟩, ?_⟩
    · change Sum.store32 (l.eval Sum.add + r.eval Sum.add) = _
      exact Int32.toInt_ofInt_of_le (by omega) (by omega)
    · simpa only [Schedule.inputs, List.length_append, Schedule.eval, Sum.add] using total

theorem exact (x : Fin d → UInt8) (z : UInt8) (w : Row d) (even : d % 2 = 0)
    (cap : d ≤ 65535) (t : Schedule Int) (perm : t.inputs.Perm (leaves x w)) :
    t.Exact Sum.add Sum.store32 ∧ execute z t (columnSum w) = ideal x z w := by
  have low : ∀ y ∈ t.inputs, y.natAbs ≤ 32768 := by
    intro y hy
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp (perm.mem_iff.mp hy)
    rw [word, partial_eq]
    have bound := clip_fits (Lanes.raw.pair (w (left i)) (w (right i)) (x (left i)) (x (right i)))
    unfold Lanes.Fits at bound
    omega
  have size : t.inputs.length = d/2 := perm.length_eq.trans List.length_ofFn
  have ok := (schedule t low (by omega)).1
  have eval : t.eval Sum.add = (leaves x w).sum := by
    rw [Schedule.eval_eq, List.sum_eq_foldr]
    unfold Reducer.fold
    apply perm.foldr_eq'
    intro a _ b _ c
    change b + (a + c) = a + (b + c)
    omega
  have product : (z.toNat * columnSum w).natAbs ≤ 255 * (128*d) := by
    rw [Int.natAbs_mul]
    exact Nat.mul_le_mul (by have := z.toNat_lt; simp; omega) (columnSum_bound w)
  have store : Sum.store32 (z.toNat * columnSum w) = z.toNat * columnSum w :=
    Int32.toInt_ofInt_of_le (by omega) (by omega)
  refine ⟨ok, ?_⟩
  rw [execute, Schedule.machine_eq _ _ _ ok, eval, store]
  change Sum.store32 (ideal x z w) = _
  have := ideal_bound x z w even
  exact Int32.toInt_ofInt_of_le (by omega) (by omega)

def Clean (w : Row d) : Prop :=
  ∀ i : Fin (d/2), ∀ x y, Lanes.Fits (Lanes.raw.pair (w (left i)) (w (right i)) x y)

theorem clean_eq (even : d % 2 = 0) (x : Fin d → UInt8) (z : UInt8) (w : Row d) (safe : Clean w) :
    ideal x z w = affine x z w := by
  let f := fun j => ((x j).toNat - (z.toNat : Int)) * (w j).toInt
  have step (i : Fin (d / 2)) : word x w i - correction z w i = f (left i) + f (right i) := by
    have fits := safe i (x (left i)) (x (right i))
    have unclipped (v : Int) (ok : Lanes.Fits v) : clip v = v := by
      unfold Lanes.Fits at ok
      unfold clip
      omega
    rw [word, partial_eq, unclipped _ fits]
    simp only [Lanes.pair, Lanes.zero, Int.sub_zero, f, correction, Int.sub_mul]
    omega
  rw [corrected even]
  simp only [step]
  rw [unpair even f]
  rfl

theorem coefficient_sum (s : Swaps) (w v : Row d) (placed : ∀ k, v (order s k) = w k) :
    columnSum w = columnSum v := by
  have h := affine_eq s (fun _ => 1) 0 w v placed
  have unit : (((1 : UInt8).toNat : Int) - ((0 : UInt8).toNat : Int)) = 1 := by decide +kernel
  simpa only [affine, columnSum, Function.comp_def, unit, Int.one_mul] using h

end Narrow

namespace Request

theorem RowsFit.clean {r : Request} {b : ByteArray} (ok : r.RowsFit .raw b)
    (row : Nat) (lt : row < r.widths.sum) : Narrow.Clean (weight b r.depth row) := by
  intro i x y
  simpa [weight, Narrow.left, Narrow.right, Nat.add_assoc] using ok.2 row lt i.val i.isLt x y

inductive Layout
  | packed
  | ordered
  deriving DecidableEq

def Layout.select {α : Type} (layout : Layout) (packed ordered : α) : α :=
  match layout with
  | .packed => packed
  | .ordered => ordered

/-- Both safe policies have the same external ABI. The packed policy
    removes the Gather. The ordered policy keeps it and retains the
    original coefficient order inside each row. -/
def Lowered (r : Request) (mode : Layout) : Prop :=
  r.Correct ∧ r.depth % 2 = 0 ∧
  ∀ (indices : Array Nat) (source bank sums : ByteArray),
    r.verify indices source bank sums = true →
    r.scan .raw (mode.select bank source) = true →
    ∀ (x : Index r.frame → Fin r.depth → UInt8) (z : UInt8)
      (a : Index r.frame) (i j : Nat) (hi : i < r.widths.length), j < r.widths[i] →
    let u := x a ∘ order r.swaps
    let w := weight source r.depth (r.original i j)
    let v := weight (mode.select bank source) r.depth (r.packed i j)
    ∀ t : Schedule Int, t.inputs.Perm (Narrow.leaves (mode.select (x a) u) v) →
      t.Exact Sum.add Sum.store32 ∧
      Narrow.execute z t (readSum sums (r.packed i j)) = affine u z w

theorem lowered (r : Request) (mode : Layout) (h : r.Formed ∧ r.depth % 2 = 0) :
    r.Lowered mode := by
  refine ⟨r.correct h.1, h.2, ?_⟩
  intro indices source bank sums checked fits x z a i j hi hj u w v t perm
  have packed := (verify_spec checked).2
  obtain ⟨same, lt⟩ := aligned h.1 i j hi hj
  have safe : Narrow.Clean v := ((scan_iff ..).mp fits).clean _ (same ▸ lt)
  obtain ⟨ok, result⟩ := Narrow.exact _ z _ h.2 h.1.2.2.1 t perm
  refine ⟨ok, ?_⟩
  rw [Narrow.clean_eq h.2 _ _ _ safe] at result
  obtain ⟨placed, total⟩ := packed.2.2.2.2.2 _ lt
  rw [same, total]
  unfold v at result
  rw [same] at result
  cases mode with
  | ordered =>
    rw [← Narrow.coefficient_sum _ _ _ placed]
    exact result
  | packed =>
    rw [affine_eq r.swaps (x a) z w _ placed]
    exact result

end Request
end StableHLO.Gather
