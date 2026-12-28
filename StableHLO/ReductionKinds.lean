import StableHLO.Reduction

/-!
# Exact arithmetic contracts for shard reductions

All three kinds of inputs have a fixed-width representation. For a widened
sum, evaluate over the integers and prove that storing every intermediate
in signed i32 leaves its value unchanged. No wraparound law is assumed.
-/

namespace StableHLO.Reduction
variable {α : Type}

namespace Schedule

/-- Storage is exact at every node, including any inserted identities. -/
def Exact (a : Reducer α) (store : α → α) : Schedule α → Prop
  | .value x => store x = x
  | .seed => store a.init = a.init
  | .branch l r => l.Exact a store ∧ r.Exact a store ∧
      store (a.op (l.eval a) (r.eval a)) = a.op (l.eval a) (r.eval a)

/-- The input values and initial scalar already have the accumulator type.
    Store the result of every binary operation at the target width. -/
def machine (a : Reducer α) (store : α → α) : Schedule α → α
  | .value x => x
  | .seed => a.init
  | .branch l r => store (a.op (l.machine a store) (r.machine a store))

theorem machine_eq (a : Reducer α) (store : α → α) (t : Schedule α)
    (h : t.Exact a store) : t.machine a store = t.eval a := by
  induction t with
  | value | seed => rfl
  | branch l r ihl ihr =>
    rw [Exact] at h
    rw [machine, ihl h.1, ihr h.2.1, h.2.2, eval]

theorem exact_id (a : Reducer α) (t : Schedule α) : t.Exact a id := by
  induction t <;> simp_all [Exact]

theorem machine_splice (a : Reducer α) (store : α → α) (t : Schedule (Schedule α)) :
    t.splice.machine a store = (t.map (machine a store)).machine a store := by
  induction t <;> simp_all [splice, machine, map]

end Schedule

namespace Sum

def add : Reducer Int := ⟨(· + ·), 0, Int.add_assoc, Int.zero_add, Int.add_zero⟩

def store32 (x : Int) : Int := (Int32.ofInt x).toInt

/-- Independent of the tree shape, every sum of n signed bytes is in this
    interval. The count excludes any identity leaves. -/
theorem bounds (t : Schedule Int)
    (bytes : ∀ x ∈ t.inputs, -128 ≤ x ∧ x ≤ 127) :
    -128 * (t.inputs.length : Int) ≤ t.eval add ∧
      t.eval add ≤ 127 * (t.inputs.length : Int) := by
  induction t with
  | seed => simp [Schedule.inputs, Schedule.eval, add]
  | value x =>
    have := bytes x (by simp [Schedule.inputs])
    simpa [Schedule.inputs, Schedule.eval]
  | branch l r ihl ihr =>
    have hl := ihl fun x hx => bytes x (List.mem_append_left _ hx)
    have hr := ihr fun x hx => bytes x (List.mem_append_right _ hx)
    rw [Schedule.inputs, List.length_append, Schedule.eval]
    change -128 * _ ≤ l.eval add + r.eval add ∧ l.eval add + r.eval add ≤ 127 * _
    omega

theorem exact (t : Schedule Int)
    (bytes : ∀ x ∈ t.inputs, -128 ≤ x ∧ x ≤ 127)
    (cap : t.inputs.length ≤ 16777216) : t.Exact add store32 := by
  induction t with
  | seed => rw [Schedule.Exact]; decide
  | value x =>
    have := bytes x (by simp [Schedule.inputs])
    exact Int32.toInt_ofInt_of_le (by omega) (by omega)
  | branch l r ihl ihr =>
    have bound := bounds (.branch l r) bytes
    rw [Schedule.inputs, List.length_append] at cap
    refine ⟨ihl (fun x hx => bytes x (List.mem_append_left _ hx)) (by omega),
            ihr (fun x hx => bytes x (List.mem_append_right _ hx)) (by omega), ?_⟩
    change store32 ((Schedule.branch l r).eval add) = _
    rw [Schedule.inputs, List.length_append] at bound
    exact Int32.toInt_ofInt_of_le (by omega) (by omega)

/-- One extra -128 past the accepted row bound would already underflow.
    This obstruction concerns unrestricted input bytes. -/
theorem sharp : store32 (-128 * 16777216) = -128 * 16777216 ∧
    store32 (-128 * 16777217) ≠ -128 * 16777217 := by decide +kernel

end Sum

namespace Extremum

def hi (x y : Int32) := if x.toInt ≤ y.toInt then y else x
def lo (x y : Int32) := if x.toInt ≤ y.toInt then x else y

private theorem hi_val (x y : Int32) : (hi x y).toInt = max x.toInt y.toInt := by
  unfold hi
  split
  · next h => exact (Int.max_eq_right h).symm
  · next h => exact (Int.max_eq_left (by omega)).symm

private theorem lo_val (x y : Int32) : (lo x y).toInt = min x.toInt y.toInt := by
  unfold lo
  split
  · next h => exact (Int.min_eq_left h).symm
  · next h => exact (Int.min_eq_right (by omega)).symm

def maximum : Reducer Int32 where
  op := hi
  init := Int32.minValue
  assoc x y z := by
    apply Int32.toInt_inj.mp
    simp only [hi_val, Int.max_assoc]
  left x := by rw [← Int32.toInt_inj, hi_val, Int.max_eq_right (Int32.minValue_le_toInt x)]
  right x := by rw [← Int32.toInt_inj, hi_val, Int.max_eq_left (Int32.minValue_le_toInt x)]

def minimum : Reducer Int32 where
  op := lo
  init := Int32.maxValue
  assoc x y z := by
    apply Int32.toInt_inj.mp
    simp only [lo_val, Int.min_assoc]
  left x := by rw [← Int32.toInt_inj, lo_val, Int.min_eq_right (Int32.toInt_le x)]
  right x := by rw [← Int32.toInt_inj, lo_val, Int.min_eq_left (Int32.toInt_le x)]

end Extremum

inductive Kind where
  | sumI8 | maxI32 | minI32 | anyI1 | allI1
  deriving DecidableEq

namespace Kind

abbrev Input : Kind → Type
  | .sumI8 => BitVec 8
  | .maxI32 | .minI32 => Int32
  | .anyI1 | .allI1 => Bool

abbrev Acc : Kind → Type
  | .sumI8 => Int
  | .maxI32 | .minI32 => Int32
  | .anyI1 | .allI1 => Bool

def convert : (k : Kind) → k.Input → k.Acc
  | .sumI8 => BitVec.toInt
  | .maxI32 => id
  | .minI32 => id
  | .anyI1 => id
  | .allI1 => id

def reducer : (k : Kind) → Reducer k.Acc
  | .sumI8 => Sum.add
  | .maxI32 => Extremum.maximum
  | .minI32 => Extremum.minimum
  | .anyI1 => ⟨(· || ·), false, Bool.or_assoc, Bool.false_or, Bool.or_false⟩
  | .allI1 => ⟨(· && ·), true, Bool.and_assoc, Bool.true_and, Bool.and_true⟩

def store : (k : Kind) → k.Acc → k.Acc
  | .sumI8 => Sum.store32
  | _ => id

/-- Encode the actual typed unit as an integer for comparison with MLIR. -/
def code : (k : Kind) → k.Acc → Int
  | .sumI8 => id
  | .maxI32 => Int32.toInt
  | .minI32 => Int32.toInt
  | .anyI1 => fun b => if (b : Bool) then 1 else 0
  | .allI1 => fun b => if (b : Bool) then 1 else 0

def initial (k : Kind) : Int := k.code k.reducer.init

theorem comm (k : Kind) (x y : k.Acc) : k.reducer.op x y = k.reducer.op y x := by
  cases k with
  | sumI8 => exact Int.add_comm _ _
  | anyI1 => exact Bool.or_comm _ _
  | allI1 => exact Bool.and_comm _ _
  | maxI32 =>
    change Extremum.hi x y = Extremum.hi y x
    rw [← Int32.toInt_inj, Extremum.hi_val, Extremum.hi_val, Int.max_comm]
  | minI32 =>
    change Extremum.lo x y = Extremum.lo y x
    rw [← Int32.toInt_inj, Extremum.lo_val, Extremum.lo_val, Int.min_comm]

/-- Safety for arbitrary parenthesization, including the spliced schedule. -/
theorem exact (k : Kind) (xs : List k.Input) (t : Schedule k.Acc)
    (h : t.inputs = xs.map k.convert)
    (cap : k = .sumI8 → xs.length ≤ 16777216) :
    t.Exact k.reducer k.store := by
  cases k with
  | sumI8 =>
    apply Sum.exact
    · intro x hx
      rw [h] at hx
      obtain ⟨b, _, rfl⟩ := List.mem_map.mp hx
      have lo := BitVec.le_toInt (x := (b : BitVec 8))
      have hi := BitVec.toInt_lt (x := (b : BitVec 8))
      change -128 ≤ (b : BitVec 8).toInt ∧ (b : BitVec 8).toInt ≤ 127
      omega
    · simpa only [h, List.length_map] using cap rfl
  | maxI32 | minI32 | anyI1 | allI1 => exact Schedule.exact_id _ _

end Kind

end StableHLO.Reduction
