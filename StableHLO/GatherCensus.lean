import StableHLO.GatherNarrow

/-!
# Count unsafe adjacent pairs using a compiled i32-only decoder

For a physical weight row, exercise at most 254 adjacent pairs per
input row. At zero point 255 the correction is invisible modulo 255.
The decoder uses two signed remainders to avoid doubling an arbitrary
i32 output. The selected windows cover each adjacent pair exactly once.
-/

namespace StableHLO.Gather.Census
open Projection Reduction Narrow

variable {d : Nat}

/-- StableHLO integer remainder truncates towards zero. The positive
    translation by 510 ensures the second remainder is nonnegative. -/
def decode (y : Int) : Int :=
  let r := y.tmod 255
  (Sum.store32 (510 - Sum.store32 (2*r))).tmod 255

theorem decode_eq (y : Int) : decode y = (-2*y) % 255 := by
  have e := @Int.tmod_eq_emod y 255
  have small : -255 ≤ y.tmod 255 ∧ y.tmod 255 < 255 := by
    rw [e]
    split <;> omega
  have a : Sum.store32 (2 * y.tmod 255) = 2 * y.tmod 255 :=
    Int32.toInt_ofInt_of_le (by omega) (by omega)
  have b : Sum.store32 (510 - 2 * y.tmod 255) = 510 - 2 * y.tmod 255 :=
    Int32.toInt_ofInt_of_le (by omega) (by omega)
  rw [decode, a, b, Int.tmod_eq_emod]
  simp only [show 0 ≤ 510 - 2 * y.tmod 255 by omega, true_or, ↓reduceIte]
  rw [e]
  split <;> omega

def mark (w : Row d) (i : Fin (d/2)) : Int :=
  if Lanes.raw.safe (w (left i)) (w (right i)) then 0 else 1

def unsafeCount (w : Row d) := (List.ofFn (mark w)).sum

def probe (select : Nat → Bool) (j : Fin d) : UInt8 :=
  if select (j.val / 2) then 255 else 0

def hit (select : Nat → Bool) (w : Row d) (i : Fin (d/2)) : Int :=
  if select i.val then mark w i else 0

theorem one (select : Nat → Bool) (w : Row d) (i : Fin (d/2)) :
    decode (word (probe select) w i) = hit select w i := by
  rw [decode_eq, word, partial_eq, probe, probe]
  have e : (left i).val / 2 = i.val := by simp [left]
  have o : (right i).val / 2 = i.val := by unfold right; dsimp; omega
  rw [e, o]
  have hi : ((255 : UInt8).toNat : Int) = 255 := rfl
  by_cases s : select i.val = true
  · simp only [hit, s, ↓reduceIte, mark, Lanes.safe, decide_eq_true_eq, clip, Lanes.pair, Lanes.zero, hi]
    split <;> omega
  · simp [hit, s, clip, Lanes.pair, Lanes.zero]
    decide +kernel

private theorem scan_sum (n : Nat) (f g : Fin n → Int) (ok : ∀ i, decode (f i) = g i) :
    decode (List.ofFn f).sum = (List.ofFn g).sum % 255 := by
  induction n with
  | zero => simp [decode_eq]
  | succ n ih =>
    have h := ih (fun i => f i.succ) (fun i => g i.succ) (fun _ => ok _)
    have head := ok 0
    rw [List.ofFn_succ, List.ofFn_succ, List.sum_cons, List.sum_cons]
    rw [decode_eq] at h head ⊢
    omega

theorem residue (select : Nat → Bool) (w : Row d) :
    decode (ideal (probe select) 255 w) = (List.ofFn (hit select w)).sum % 255 := by
  have h := scan_sum _ _ _ (one select w)
  rw [decode_eq] at h ⊢
  have hi : ((255 : UInt8).toNat : Int) = 255 := rfl
  rw [ideal, leaves, hi]
  omega

/-- Counts ignore the first two rows, an all-zero-byte anchor and an
    all-255 row that can suffer cancellation. -/
def windows (d : Nat) := (d + 507) / 508
def active (r i : Nat) := decide (i / 254 = r)
def span (r n : Nat) := min n ((r+1)*254) - min n (r*254)

theorem span_next (r n : Nat) :
    span r (n+1) = span r n + if active r n then 1 else 0 := by
  simp only [active, span, decide_eq_true_eq]
  split <;> omega

theorem selected (r n : Nat) (f : Fin n → Int) (ok : ∀ i, 0 ≤ f i ∧ f i ≤ 1) :
    let result := (List.ofFn fun i => if active r i.val then f i else 0).sum
    0 ≤ result ∧ result ≤ (span r n : Int) := by
  induction n with
  | zero => simp
  | succ n ih =>
    have h := ih (fun i => f (Fin.castLE (Nat.le_succ n) i)) (fun _ => ok _)
    have last := ok (Fin.natAdd n (0 : Fin 1))
    dsimp only
    rw [List.ofFn_add (n := n) (m := 1), List.sum_append, span_next]
    simp [List.ofFn_succ] at h last ⊢
    split <;> omega

theorem tile (w : Row d) (r : Nat) :
    decode (ideal (probe (active r)) 255 w) = (List.ofFn (hit (active r) w)).sum := by
  rw [residue]
  have h := selected r _ (mark w) (by intro i; unfold mark; split <;> omega)
  have size : span r (d/2) ≤ 254 := by unfold span; omega
  unfold hit
  omega

private theorem sum_add (n : Nat) (f g : Fin n → Int) :
    (List.ofFn fun i => f i + g i).sum = (List.ofFn f).sum + (List.ofFn g).sum := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.ofFn_succ, List.ofFn_succ, List.ofFn_succ, List.sum_cons, List.sum_cons, List.sum_cons]
    rw [ih (fun i => f i.succ) (fun i => g i.succ)]
    omega

private theorem zeros (n : Nat) : (List.ofFn fun _ : Fin n => (0 : Int)).sum = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => rw [List.ofFn_succ, List.sum_cons, ih, Int.zero_add]

private theorem swap (m n : Nat) (f : Fin m → Fin n → Int) :
    (List.ofFn fun i => (List.ofFn (f i)).sum).sum =
    (List.ofFn fun j => (List.ofFn fun i => f i j).sum).sum := by
  induction m with
  | zero => simp [zeros]
  | succ m ih =>
    rw [List.ofFn_succ, List.sum_cons, ih (fun i => f i.succ)]
    simp only [List.ofFn_succ (n := m), List.sum_cons]
    rw [sum_add n (f 0)]

private theorem single (m : Nat) (j : Fin m) (v : Int) :
    (List.ofFn fun i : Fin m => if j.val = i.val then v else 0).sum = v := by
  induction m with
  | zero => exact Fin.elim0 j
  | succ m ih =>
    cases j using Fin.cases with
    | zero => simp [List.ofFn_succ, zeros]
    | succ k =>
      rw [List.ofFn_succ, List.sum_cons]
      simpa using ih k

theorem covers (w : Row d) :
    (List.ofFn fun r : Fin (windows d) =>
      decode (ideal (probe (active r.val)) 255 w)).sum = unsafeCount w := by
  simp only [tile]
  rw [swap (windows d) (d/2) (fun r => hit (active r.val) w)]
  unfold unsafeCount
  congr 2
  funext i
  have bound : i.val / 254 < windows d := by unfold windows; omega
  simpa only [hit, active, decide_eq_true_eq] using single _ ⟨_, bound⟩ (mark w i)

private theorem nonnegative (n : Nat) (f : Fin n → Int) (h : ∀ i, 0 ≤ f i) :
    0 ≤ (List.ofFn f).sum ∧ ((List.ofFn f).sum = 0 ↔ ∀ i, f i = 0) := by
  induction n with
  | zero => simp
  | succ n ih =>
    obtain ⟨pos, eq⟩ := ih (fun i => f i.succ) (fun _ => h _)
    have := h 0
    rw [List.ofFn_succ, List.sum_cons, Fin.forall_fin_succ, ← eq]
    omega

theorem zero_iff (w : Row d) : unsafeCount w = 0 ↔ Clean w := by
  rw [unsafeCount, (nonnegative _ (mark w) (by intro i; unfold mark; split <;> omega)).2]
  simp [mark, Lanes.safe_iff, Clean]

/-- Exact U8×I8 projection outputs on the binary probe are multiples of 255. -/
theorem affine_decode (select : Nat → Bool) (w : Row d) :
    decode (affine (probe select) 255 w) = 0 := by
  let f := fun i : Fin d => if select (i.val / 2) then (0 : Int) else -(w i).toInt
  have each (i : Fin d) :
      (((probe select i).toNat : Int) - ((255 : UInt8).toNat : Int)) * (w i).toInt = 255 * f i := by
    simp only [probe, f]
    split <;> simp <;> omega
  have eq : affine (probe select) 255 w = 255 * (List.ofFn f).sum := by
    rw [← sum_mul, affine]
    simp only [each]
    rfl
  rw [decode_eq, eq]
  omega

/-- A finite set of byte probes characterizes exactness on every activation
    and zero point. A nonzero count proves a real output discrepancy even
    if some clipped terms cancel on the all-255 anchor. -/
theorem complete (w : Row d) (even : d % 2 = 0) :
    (∀ r : Fin (windows d), ideal (probe (active r.val)) 255 w =
      affine (probe (active r.val)) 255 w) ↔
    ∀ (x : Fin d → UInt8) (z : UInt8), ideal x z w = affine x z w := by
  refine ⟨?_, fun h _ => h _ _⟩
  intro probes x z
  apply clean_eq even
  rw [← zero_iff, ← covers]
  simp only [probes, affine_decode]
  exact zeros _

theorem exact_iff (w : Row d) (even : d % 2 = 0) :
    unsafeCount w = 0 ↔ ∀ (x : Fin d → UInt8) (z : UInt8), ideal x z w = affine x z w := by
  constructor
  · intro h x z
    exact clean_eq even x z w ((zero_iff w).mp h)
  · intro h
    rw [← covers]
    simp only [h, affine_decode]
    exact zeros _

def readout (w : Row d) (t : Fin (windows d) → Schedule Int) (r : Fin (windows d)) : Int :=
  decode (Narrow.execute 255 (t r) (columnSum w))

def Samples (w : Row d) (t : Fin (windows d) → Schedule Int) :=
  ∀ r, (t r).inputs.Perm (leaves (probe (active r.val)) w)

/-- After the explicit i16 projection, the decoder sums just the window
    rows of the observed i32 matrix. No weight or reference output enters
    the decoder. Every exactness fact is uniform in the reduction trees. -/
theorem measured (w : Row d) (even : d % 2 = 0) (cap : d ≤ 65535)
    (t : Fin (windows d) → Schedule Int) (rows : Samples w t)
    (u : Schedule Int) (order : u.inputs.Perm (List.ofFn (readout w t))) :
    (∀ r, (t r).Exact Sum.add Sum.store32) ∧ u.Exact Sum.add Sum.store32 ∧
    u.machine Sum.add Sum.store32 = unsafeCount w := by
  have each := fun r => Narrow.exact _ 255 _ even cap _ (rows r)
  have bound : ∀ x ∈ u.inputs, x.natAbs ≤ 32768 := by
    intro x hx
    obtain ⟨r, rfl⟩ := List.mem_ofFn.mp (order.mem_iff.mp hx)
    rw [readout, decode_eq]
    omega
  have len : u.inputs.length = windows d := order.length_eq.trans List.length_ofFn
  have ok := (Narrow.schedule u bound (by unfold windows at len; omega)).1
  refine ⟨fun r => (each r).1, ok, ?_⟩
  have evaluate : u.eval Sum.add = (List.ofFn (readout w t)).sum := by
    rw [Schedule.eval_eq, List.sum_eq_foldr]
    unfold Reducer.fold
    apply order.foldr_eq'
    intro a _ b _ c
    change b + (a + c) = a + (b + c)
    omega
  rw [Schedule.machine_eq _ _ _ ok, evaluate, ← covers]
  congr 2
  funext r
  rw [readout, (each r).2]

/-- Connect the black-box census and the byte-wise static scan on
    exactly the same bank. Row width is the original projection depth. -/
def Observed (r : Request) (bank : ByteArray) (results : Fin r.widths.sum → Int) : Prop :=
  ∀ j, let w := weight bank r.depth j.val
        ∃ t : Fin (windows r.depth) → Schedule Int, ∃ u : Schedule Int,
        Samples w t ∧ u.inputs.Perm (List.ofFn (readout w t)) ∧
        results j = u.machine Sum.add Sum.store32

theorem scan_iff (r : Request) (formed : r.Formed) (even : r.depth % 2 = 0)
    (bank : ByteArray) (size : bank.size = r.widths.sum * r.depth)
    (results : Fin r.widths.sum → Int) (seen : Observed r bank results) :
    r.scan .raw bank = true ↔ ∀ j, results j = 0 := by
  have eq (j : Fin r.widths.sum) : results j = unsafeCount (weight bank r.depth j.val) := by
    obtain ⟨t, u, rows, order, value⟩ := seen j
    exact value.trans (measured _ even formed.2.2.1 t rows u order).2.2
  rw [Request.scan_iff]
  constructor
  · intro safe j
    rw [eq, zero_iff]
    exact safe.clean _ j.isLt
  · intro clean
    refine ⟨⟨even, size⟩, ?_⟩
    intro j hj i hi k x y
    have row := clean ⟨j,hj⟩
    rw [eq, zero_iff] at row
    simpa [weight, left, right, k, Nat.add_assoc] using row ⟨i,hi⟩ x y

end StableHLO.Gather.Census

namespace StableHLO.Gather.Request

/-- A census input has exactly one batch, two anchors and one row per
    window. Its outputs determine both the exact per-channel counts and
    the static safety precondition used by `Lowered`. -/
def Counted (r : Request) : Prop :=
  r.Correct ∧ r.depth % 2 = 0 ∧ r.frame = [1, 2 + Census.windows r.depth] ∧
    ∀ (bank : ByteArray) (results : Fin r.widths.sum → Int),
      bank.size = r.widths.sum * r.depth → Census.Observed r bank results →
      (∀ j, results j = Census.unsafeCount (weight bank r.depth j.val)) ∧
      (r.scan .raw bank = true ↔ ∀ j, results j = 0) ∧
      ∀ j, results j = 0 ↔ ∀ (x : Fin r.depth → UInt8) (z : UInt8),
        let w := weight bank r.depth j.val
        Narrow.ideal x z w = Projection.affine x z w

theorem counted (r : Request)
    (h : r.Formed ∧ r.depth % 2 = 0 ∧ r.frame = [1, 2 + Census.windows r.depth]) :
    r.Counted := by
  refine ⟨r.correct h.1, h.2.1, h.2.2, ?_⟩
  intro bank results size seen
  have eq (j : Fin r.widths.sum) : results j = Census.unsafeCount (weight bank r.depth j.val) := by
    obtain ⟨t, u, rows, order, value⟩ := seen j
    exact value.trans (Census.measured _ h.2.1 h.1.2.2.1 t rows u order).2.2
  refine ⟨eq, Census.scan_iff r h.1 h.2.1 _ size _ seen, ?_⟩
  intro j
  rw [eq]
  exact Census.exact_iff _ h.2.1

end StableHLO.Gather.Request
