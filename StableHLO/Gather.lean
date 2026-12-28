import StableHLO.Projection

/-!
# Absorb a shared activation gather into a packed bank of byte weights

The source selects activation p[i] before each signed dot. The target
instead places each original coefficient i in packed slot p[i]. Output
channels are concatenated in operand order and read by unit-stride slices.
Each source sum and dot may have independent reduction schedules.
-/

namespace StableHLO.Gather
open Reduction Projection
variable {d : Nat}

abbrev Swaps := List (Nat × Nat)

private def exchange {α : Type} (a : Array α) (s : Nat × Nat) :=
  a.swapIfInBounds s.1 s.2

private theorem rearrange {α : Type} (a : Array α) (s : Swaps) :
    (s.foldl exchange a).Perm a := by
  induction s generalizing a with
  | nil => exact .rfl
  | cons x xs ih =>
    rw [List.foldl_cons]
    apply (ih _).trans
    unfold exchange Array.swapIfInBounds
    split
    · split
      · exact Array.swap_perm _ _
      · exact .rfl
    · exact .rfl

/-- A swap sequence is an efficient certificate for a dense index table.
    Out-of-bounds swaps are no-ops, so the result is always a permutation.
    The byte checker separately requires equality to every actual index. -/
def table (d : Nat) (s : Swaps) : Array (Fin d) := s.foldl exchange (List.finRange d).toArray

theorem table_perm (d : Nat) (s : Swaps) :
    (table d s).toList.Perm (List.finRange d) := by
  simpa [table, Array.perm_iff_toList_perm] using rearrange (List.finRange d).toArray s

@[simp] theorem table_size (d : Nat) (s : Swaps) : (table d s).size = d := by
  simpa using (table_perm d s).length_eq

def order (s : Swaps) (i : Fin d) : Fin d :=
  (table d s)[i.val]'(by simp)

theorem order_perm (d : Nat) (s : Swaps) :
    (List.ofFn (order (d := d) s)).Perm (List.finRange d) := by
  have eq : List.ofFn (order (d := d) s) = (table d s).toList := by
    apply List.ext_getElem
    · simp
    · intro i hi hj
      simp [order]
  rw [eq]
  exact table_perm d s

theorem order_injective (s : Swaps) (i j : Fin d) :
    order s i = order s j ↔ i = j := by
  constructor
  · intro h
    have distinct := (order_perm d s).nodup_iff.mpr (List.nodup_finRange d)
    apply Fin.ext
    apply distinct.eq_of_getElem_eq (by simp) (by simp)
    simpa using h
  · exact congrArg (order s)

/-- Ordered source terms and target terms differ by a permutation. -/
theorem affine_eq (s : Swaps) (x : Fin d → UInt8) (z : UInt8) (w v : Row d)
    (placed : ∀ k, v (order s k) = w k) :
    affine (x ∘ order s) z w = affine x z v := by
  let f (i : Fin d) := ((x i).toNat - (z.toNat : Int)) * (v i).toInt
  have hp := (order_perm d s).map f
  simp only [List.finRange, List.map_ofFn, Function.comp_def, f, placed] at hp
  unfold affine Reducer.fold
  apply hp.foldr_eq'
  intro a _ b _ c
  change b + (a + c) = a + (b + c)
  omega

/-- Arithmetic emitted around an i8 × i8 → i32 projection. -/
def execute (z : UInt8) (s : Schedule Int) (total : Int) : Int :=
  Sum.store32 (s.machine Sum.add Sum.store32 + Sum.store32 ((128 - (z.toNat : Int)) * total))

def dotInputs (u : Fin d → UInt8) (w : Row d) (t : Schedule Int) :=
  t.inputs.Perm (products (signed ∘ u) w)

def sumInputs (w : Row d) (s : Schedule Int) :=
  s.inputs.Perm (List.ofFn fun i => (w i).toInt)

theorem preserved (s : Swaps) (x : Fin d → UInt8) (z : UInt8) (w v : Row d)
    (total : Int) (placed : ∀ k, v (order s k) = w k) (summed : total = columnSum v)
    (cap : d ≤ 65535) (before sums after : Schedule Int)
    (src : dotInputs (x ∘ order s) w before) (sum : sumInputs w sums)
    (dst : dotInputs x v after) :
    before.Exact Sum.add Sum.store32 ∧ sums.Exact Sum.add Sum.store32 ∧
    after.Exact Sum.add Sum.store32 ∧
    execute z before (sums.machine Sum.add Sum.store32) = affine (x ∘ order s) z w ∧
    execute z after total = affine (x ∘ order s) z w := by
  obtain ⟨b, c, _, ref⟩ := affine_exact _ z _ cap before sums src sum
  let t := Schedule.ordered (List.ofFn fun i => (v i).toInt)
  have ts : sumInputs v t := by simp [sumInputs, t]
  obtain ⟨a, e, _, target⟩ := affine_exact _ z _ cap after t dst ts
  have stored : t.machine Sum.add Sum.store32 = columnSum v := by
    rw [Schedule.machine_eq _ _ _ e, Schedule.eval_eq]
    simp only [t, Schedule.inputs_ordered, columnSum]
  refine ⟨b, c, a, ref, ?_⟩
  rw [affine_eq s x z w v placed, summed, ← stored]
  exact target

structure Request where
  frame : Shape
  depth : Nat
  widths : List Nat
  starts : List Nat
  swaps : Swaps

namespace Request

def offsets (start : Nat) : List Nat → List Nat
  | [] => []
  | n :: ns => start :: offsets (start + n) ns

def Formed (r : Request) : Prop :=
  0 < r.frame.prod ∧ 0 < r.depth ∧ r.depth ≤ 65535 ∧
  r.widths ≠ [] ∧ (∀ n ∈ r.widths, 0 < n) ∧ r.starts = offsets 0 r.widths

instance (r : Request) : Decidable r.Formed := by unfold Formed; infer_instance

private theorem location (widths : List Nat) (start i j : Nat)
    (hi : i < widths.length) (hj : j < widths[i]) :
    (offsets start widths)[i]? = some (start + (widths.take i).sum) ∧
    (widths.take i).sum + j < widths.sum := by
  induction widths generalizing start i with
  | nil => simp at hi
  | cons n ns ih =>
    cases i with
    | zero =>
      simp only [List.getElem_cons_zero] at hj
      simp [offsets]
      omega
    | succ i =>
      simp only [List.length_cons] at hi
      simp only [List.getElem_cons_succ] at hj
      obtain ⟨eq, bound⟩ := ih (start + n) i (by omega) hj
      simp only [offsets, List.getElem?_cons_succ, eq, List.take_succ_cons, List.sum_cons]
      simp [Nat.add_assoc, bound]

def original (r : Request) (i j : Nat) := (r.widths.take i).sum + j

def packed (r : Request) (i j : Nat) := (r.starts[i]?.getD r.widths.sum) + j

theorem aligned {r : Request} (ok : r.Formed) (i j : Nat) (hi : i < r.widths.length)
    (hj : j < r.widths[i]) :
    r.packed i j = r.original i j ∧ r.original i j < r.widths.sum := by
  obtain ⟨atPos, bound⟩ := location r.widths 0 i j hi hj
  refine ⟨?_, bound⟩
  simp [packed, original, ok.2.2.2.2.2, atPos]

end Request

def pulse (i j : Fin d) : UInt8 := if i = j then 129 else 128

private theorem zeros (d : Nat) : Sum.add.fold (List.ofFn fun _ : Fin d => (0 : Int)) = 0 := by
  induction d with
  | zero => rfl
  | succ d ih =>
    rw [List.ofFn_succ]
    change 0 + Sum.add.fold _ = _
    rw [ih, Int.zero_add]

private theorem impulse (i : Fin d) (z : Int) :
    Sum.add.fold (List.ofFn fun j : Fin d => if i = j then z else 0) = z := by
  induction d with
  | zero => exact Fin.elim0 i
  | succ d ih =>
    cases i using Fin.cases with
    | zero =>
      rw [List.ofFn_succ]
      have h (j : Fin d) := Ne.symm (Fin.succ_ne_zero j)
      simp only [↓reduceIte, h]
      change z + Sum.add.fold _ = z
      rw [zeros, Int.add_zero]
    | succ i =>
      rw [List.ofFn_succ]
      simp only [Fin.succ_ne_zero, ↓reduceIte, Fin.succ_inj]
      change 0 + Sum.add.fold _ = z
      rw [ih, Int.zero_add]

theorem pulse_at (i : Fin d) (w : Row d) : affine (pulse i) 128 w = (w i).toInt := by
  have term (j : Fin d) :
      ((pulse i j).toNat - ((128 : UInt8).toNat : Int)) * (w j).toInt =
        if i = j then (w i).toInt else 0 := by
    unfold pulse
    split
    next eq =>
      subst j
      have : ((129 : UInt8).toNat - ((128 : UInt8).toNat : Int)) = 1 := by decide +kernel
      rw [this, Int.one_mul]
    next => rw [Int.sub_self, Int.zero_mul]
  unfold affine
  simp only [term]
  exact impulse _ _

namespace Request

/-- A single changed coefficient gives a distinguishing U8 input at
    zero point 128. At this zero point the correction is zero even when
    the supplied precomputed sums have also been corrupted. -/
def Mismatch (r : Request) (atK : Nat) (old new : Int8) : Prop :=
  r.Formed ∧ ∃ k : Fin r.depth, k.val = atK ∧
    ∀ w v : Row r.depth, w k = old → v (order r.swaps k) = new →
      let u := pulse (order r.swaps k)
      affine (u ∘ order r.swaps) 128 w ≠ affine u 128 v

theorem mismatch (r : Request) (atK : Nat) (old new : Int8)
    (ok : r.Formed ∧ atK < r.depth ∧ old ≠ new) : r.Mismatch atK old new := by
  let k : Fin r.depth := ⟨atK, ok.2.1⟩
  refine ⟨ok.1, k, rfl, ?_⟩
  intro w v ew ev
  have eq : pulse (order r.swaps k) ∘ order r.swaps = pulse k := by
    funext i
    simp [pulse, order_injective]
  dsimp only
  rw [eq, pulse_at, pulse_at, ew, ev]
  exact fun bad => ok.2.2 (Int8.toInt_inj.mp bad)

/-- With a zero offset, even a wrong precomputed sum has no effect. -/
theorem centered (u : Fin d → UInt8) (v : Row d) (cap : d ≤ 65535) (t : Schedule Int)
    (ok : dotInputs u v t) (total : Int) : execute 128 t total = affine u 128 v := by
  let sums := Schedule.ordered (List.ofFn fun i => (v i).toInt)
  have hs : sumInputs v sums := by simp [sumInputs, sums]
  have eq := (affine_exact u 128 v cap t sums ok hs).2.2.2
  have zero : 128 - ((128 : UInt8).toNat : Int) = 0 := by decide +kernel
  simpa only [execute, zero, Int.zero_mul] using eq

def MachineMismatch (r : Request) (atK : Nat) (old new : Int8) : Prop :=
  r.Formed ∧ ∃ k : Fin r.depth, k.val = atK ∧
    ∀ w v : Row r.depth, w k = old → v (order r.swaps k) = new →
      let u := pulse (order r.swaps k)
      ∀ (a b : Schedule Int), dotInputs (u ∘ order r.swaps) w a → dotInputs u v b →
        ∀ (before after : Int), execute 128 a before ≠ execute 128 b after

/-- The coefficient witness distinguishes both compiled arithmetic trees
    for every permitted reduction schedule, even if both sums are stale. -/
theorem Mismatch.machine {r : Request} {atK : Nat} {old new : Int8}
    (bad : r.Mismatch atK old new) : r.MachineMismatch atK old new := by
  obtain ⟨formed, k, eq, witness⟩ := bad
  refine ⟨formed, k, eq, ?_⟩
  intro w v hw hv u a b ha hb before after
  rw [centered _ _ formed.2.2.1 _ ha, centered _ _ formed.2.2.1 _ hb]
  exact witness w v hw hv

private theorem constant_zero (w : Row d) : dot (fun _ => signed 128) w = 0 := by
  have z : (signed 128).toInt = 0 := by decide +kernel
  simp only [dot, products, z, Int.zero_mul]
  exact zeros _

/-- All activations are 128 and the zero point is 127. A zero signed
    dot leaves the column sum as the complete projection result. -/
def WrongTotal (r : Request) (old new : Int32) : Prop :=
  r.Formed ∧ ∀ w v : Row r.depth, columnSum w = old.toInt →
    ∀ t : Schedule Int, dotInputs (fun _ => 128) v t →
      affine ((fun _ => 128) ∘ order r.swaps) 127 w ≠ execute 127 t new.toInt

theorem wrong_total (r : Request) (old new : Int32) (ok : r.Formed ∧ old ≠ new) :
    r.WrongTotal old new := by
  refine ⟨ok.1, ?_⟩
  intro w v col t ht
  have cap := ok.1.2.2.1
  have dotEq := (scheduled _ _ (by omega) t ht).2
  have factor : (128 - ((127 : UInt8).toNat : Int)) = 1 := by decide +kernel
  rw [recenter, execute, dotEq]
  simp only [Function.comp_def, constant_zero, correction, factor, col, Int.one_mul,
    Int.zero_add, Sum.store32, Int32.ofInt_toInt]
  exact fun bad => ok.2 (Int32.toInt_inj.mp bad)

end Request
end StableHLO.Gather
