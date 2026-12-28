import StableHLO.ReductionKinds

/-!
# Exact byte projections with a signed 32-bit accumulator

A schedule can regroup, permute, and pad the product list with zero seeds.
No intermediate multiplication or addition is allowed to wrap. An optional
column-sum correction implements unsigned activations with a scalar zero point.
-/

namespace StableHLO.Projection
open Reduction
variable {d : Nat}

abbrev Row (d : Nat) := Fin d → Int8

def products (x w : Row d) : List Int :=
  List.ofFn fun j => (x j).toInt * (w j).toInt

def dot (x w : Row d) : Int := Sum.add.fold (products x w)

theorem byte_abs (x : Int8) : x.toInt.natAbs ≤ 128 := by
  have := x.toInt_lt
  have := x.le_toInt
  omega

theorem product_abs (x w : Int8) : (x.toInt * w.toInt).natAbs ≤ 16384 := by
  rw [Int.natAbs_mul]
  exact Nat.mul_le_mul (byte_abs x) (byte_abs w)

private theorem bounded (x w : Row d) (n : Int) (h : n ∈ products x w) :
    n.natAbs ≤ 16384 := by
  obtain ⟨j, rfl⟩ := List.mem_ofFn.mp h
  exact product_abs _ _

theorem bounds (t : Schedule Int) (leaves : ∀ n ∈ t.inputs, n.natAbs ≤ 16384) :
    (t.eval Sum.add).natAbs ≤ 16384 * t.inputs.length := by
  induction t with
  | seed => simp [Schedule.inputs, Schedule.eval, Sum.add]
  | value x => simpa [Schedule.inputs, Schedule.eval] using leaves x (by simp [Schedule.inputs])
  | branch l r ihl ihr =>
    have hl := ihl fun x hx => leaves x (List.mem_append_left _ hx)
    have hr := ihr fun x hx => leaves x (List.mem_append_right _ hx)
    rw [Schedule.inputs, List.length_append, Schedule.eval]
    change (l.eval Sum.add + r.eval Sum.add).natAbs ≤ _
    omega

/-- All leaves, units and partial sums fit in i32. -/
theorem exact (t : Schedule Int) (leaves : ∀ n ∈ t.inputs, n.natAbs ≤ 16384)
    (cap : t.inputs.length ≤ 131071) : t.Exact Sum.add Sum.store32 := by
  induction t with
  | seed => rw [Schedule.Exact]; decide
  | value x =>
    have := leaves x (by simp [Schedule.inputs])
    exact Int32.toInt_ofInt_of_le (by omega) (by omega)
  | branch l r ihl ihr =>
    have bound := bounds (.branch l r) leaves
    rw [Schedule.inputs, List.length_append] at cap bound
    refine ⟨ihl (fun x hx => leaves x (List.mem_append_left _ hx)) (by omega),
            ihr (fun x hx => leaves x (List.mem_append_right _ hx)) (by omega), ?_⟩
    change Sum.store32 ((Schedule.branch l r).eval Sum.add) = _
    exact Int32.toInt_ofInt_of_le (by omega) (by omega)

/-- The next depth can overflow, using just the constant inputs x = w = -128. -/
theorem sharp :
    let p := (-128 : Int8).toInt * (-128 : Int8).toInt
    Sum.store32 (p * 131071) = p * 131071 ∧
    Sum.store32 (p * 131072) ≠ p * 131072 := by decide +kernel

theorem scheduled (x w : Row d) (cap : d ≤ 131071)
    (t : Schedule Int) (order : t.inputs.Perm (products x w)) :
    t.Exact Sum.add Sum.store32 ∧ t.machine Sum.add Sum.store32 = dot x w := by
  have size : t.inputs.length = d := order.length_eq.trans List.length_ofFn
  have ht := exact t (fun n hn => bounded x w n (order.mem_iff.mp hn)) (by omega)
  refine ⟨ht, ?_⟩
  rw [Schedule.machine_eq _ _ _ ht, Schedule.eval_eq]
  unfold dot Reducer.fold
  apply order.foldr_eq'
  intro a _ b _ c
  change b + (a + c) = a + (b + c)
  omega

theorem dot_bound (x w : Row d) : (dot x w).natAbs ≤ 16384 * d := by
  have h := bounds (.ordered (products x w)) (by simpa using bounded x w)
  simpa [Schedule.eval_eq, dot, products] using h

/-- Re-center an unsigned activation around 128 before a signed byte dot. -/
def signed (u : UInt8) : Int8 := Int8.ofInt ((u.toNat : Int) - 128)

@[simp] theorem signed_eq (u : UInt8) : (signed u).toInt = (u.toNat : Int) - 128 := by
  have := u.toNat_lt
  exact Int8.toInt_ofInt_of_le (by omega) (by omega)

def columnSum (w : Row d) : Int := Sum.add.fold (List.ofFn fun i => (w i).toInt)

def correction (z : UInt8) (w : Row d) : Int := (128 - (z.toNat : Int)) * columnSum w

/-- Integer part of MatMulInteger with scalar input zero point z and
    identically zero weight zero point. Scales and biases are downstream. -/
def affine (u : Fin d → UInt8) (z : UInt8) (w : Row d) : Int :=
  Sum.add.fold (List.ofFn fun i => ((u i).toNat - (z.toNat : Int)) * (w i).toInt)

theorem recenter (u : Fin d → UInt8) (z : UInt8) (w : Row d) :
    affine u z w = dot (signed ∘ u) w + correction z w := by
  induction d with
  | zero => simp [affine, dot, products, correction, columnSum, Reducer.fold, Sum.add]
  | succ d ih =>
    have rest := ih (fun i => u i.succ) (fun i => w i.succ)
    simp only [affine, dot, products, correction, columnSum, Reducer.fold, Sum.add,
      List.ofFn_succ, List.foldr_cons, Function.comp_apply, signed_eq] at rest ⊢
    rw [Int.mul_add, Int.sub_mul, Int.sub_mul, Int.sub_mul, rest]
    omega

theorem columnSum_bound (w : Row d) : (columnSum w).natAbs ≤ 128 * d := by
  let t := Schedule.ordered (List.ofFn fun i => (w i).toInt)
  have h := Sum.bounds t (by
    intro n hn
    simp only [t, Schedule.inputs_ordered] at hn
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hn
    exact ⟨(w i).le_toInt, (w i).toInt_le⟩)
  simp only [t, Schedule.eval_eq, Schedule.inputs_ordered, List.length_ofFn] at h
  unfold columnSum
  omega

theorem correction_bound (z : UInt8) (w : Row d) :
    (correction z w).natAbs ≤ 16384 * d := by
  have := z.toNat_lt
  rw [correction, Int.natAbs_mul]
  exact Nat.le_trans (Nat.mul_le_mul (show (128 - (z.toNat : Int)).natAbs ≤ 128 by omega)
    (columnSum_bound w)) (by omega)

/-- Conservative depth for adding the column-sum correction. The signed
    path alone supports twice as many terms. -/
theorem affine_exact (u : Fin d → UInt8) (z : UInt8) (w : Row d) (cap : d ≤ 65535)
    (t c : Schedule Int) (raw : t.inputs.Perm (products (signed ∘ u) w))
    (column : c.inputs.Perm (List.ofFn fun i => (w i).toInt)) :
    t.Exact Sum.add Sum.store32 ∧ c.Exact Sum.add Sum.store32 ∧
    Sum.store32 ((128 - (z.toNat : Int)) * c.machine Sum.add Sum.store32) = correction z w ∧
    Sum.store32 (t.machine Sum.add Sum.store32 + Sum.store32
      ((128 - (z.toNat : Int)) * c.machine Sum.add Sum.store32)) = affine u z w := by
  obtain ⟨ht, ht'⟩ := scheduled _ _ (by omega) t raw
  have len := column.length_eq.trans List.length_ofFn
  have hc := Sum.exact c (by
    intro n hn
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp (column.mem_iff.mp hn)
    exact ⟨(w i).le_toInt, (w i).toInt_le⟩) (by omega)
  have hc' : c.machine Sum.add Sum.store32 = columnSum w := by
    rw [Schedule.machine_eq _ _ _ hc, Schedule.eval_eq]
    unfold columnSum Reducer.fold
    apply column.foldr_eq'
    intro a _ b _ e
    change b + (a + e) = a + (b + e)
    omega
  have hb := correction_bound z w
  have he : Sum.store32 (correction z w) = correction z w :=
    Int32.toInt_ofInt_of_le (by omega) (by omega)
  have := dot_bound (signed ∘ u) w
  refine ⟨ht, hc, ?_, ?_⟩
  · rw [hc']; exact he
  · rw [ht', hc', recenter]
    change Sum.store32 (_ + Sum.store32 (correction z w)) = _
    rw [he]
    exact Int32.toInt_ofInt_of_le (by omega) (by omega)

end StableHLO.Projection
