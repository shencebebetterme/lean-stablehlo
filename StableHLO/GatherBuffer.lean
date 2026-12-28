import StableHLO.Gather

/-!
# Verify the concrete data bound to an activation-gather rewrite

Both banks are row-major signed bytes [outputs, depth]. The input bank
concatenates whole matrices in argument order. The target receives one
packed bank and its signed little-endian i32 row sums. These checks cost
linear time in the payload size and run separately from kernel replay.
-/

namespace StableHLO.Gather
open Reduction Projection

@[inline] private def readByte (bytes : ByteArray) (i : Nat) : UInt8 :=
  if h : i < bytes.size then bytes[i] else 0

def weight (bytes : ByteArray) (d row : Nat) : Row d :=
  fun k => (readByte bytes (row * d + k.val)).toInt8

def readSum (bytes : ByteArray) (row : Nat) : Int :=
  let word := fun i => (readByte bytes (4 * row + i)).toNat
  (UInt32.ofNat (word 0 + 256 * (word 1 + 256 * (word 2 + 256 * word 3)))).toInt32.toInt

private def countDown (test : Nat → Bool) : Nat → Bool
  | 0 => true
  | i+1 => test i && countDown test i

private theorem countDown_eq (f : Nat → Bool) (n : Nat) :
    countDown f n = true ↔ ∀ i < n, f i = true := by
  induction n with
  | zero => simp [countDown]
  | succ n ih =>
    simp only [countDown, Bool.and_eq_true, ih]
    constructor
    · intro h i hi
      rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hi) with less | eq
      · exact h.2 i less
      · exact eq.symm ▸ h.1
    · exact fun h => ⟨h n (by omega), fun i hi => h i (by omega)⟩

private def rowSum (bytes : ByteArray) (base : Nat) : Nat → Int → Int
  | 0, acc => acc
  | i+1, acc => rowSum bytes base i ((readByte bytes (base + i)).toInt8.toInt + acc)

private theorem rowSum_eq (bytes : ByteArray) (base d : Nat) (acc : Int) :
    rowSum bytes base d acc =
      Sum.add.fold (List.ofFn fun i : Fin d => (readByte bytes (base + i.val)).toInt8.toInt) + acc := by
  induction d generalizing acc with
  | zero => simp [rowSum, Reducer.fold, Sum.add]
  | succ n ih =>
    rw [rowSum, ih, List.ofFn_add (n := n) (m := 1), Reducer.fold_append]
    simp [Reducer.fold, Sum.add, List.ofFn_succ, Int.add_assoc]

@[inline] private def index {d : Nat} (t : Array (Fin d)) (k : Nat) : Nat :=
  if h : k < t.size then t[k].val else d

private theorem index_eq {d : Nat} (s : Swaps) (k : Fin d) :
    index (table d s) k.val = (order s k).val := by simp [index, order]

namespace Request

/-- Also compare a dense copy of the actual gather indices. This guards the
    conversion of those indices into a short list of swaps. -/
def verify (r : Request) (indices : Array Nat) (source bank sums : ByteArray) : Bool :=
  let t := table r.depth r.swaps
  let n := r.widths.sum
  decide (r.Formed ∧ indices.size = r.depth ∧ source.size = n * r.depth ∧
          bank.size = n * r.depth ∧ sums.size = 4 * n) &&
  countDown (fun k => (indices[k]?.getD r.depth) == index t k) r.depth &&
  countDown (fun j =>
    let base := j * r.depth
    countDown (fun k => readByte source (base+k) == readByte bank (base+index t k)) r.depth &&
    readSum sums j == rowSum bank base r.depth 0) n

def Packed (r : Request) (indices : Array Nat) (source bank sums : ByteArray) : Prop :=
  indices.size = r.depth ∧ source.size = r.widths.sum * r.depth ∧
  bank.size = r.widths.sum * r.depth ∧ sums.size = 4 * r.widths.sum ∧
  (∀ k : Fin r.depth, indices[k.val]? = some (order r.swaps k).val) ∧
  ∀ j < r.widths.sum,
    (∀ k, weight bank r.depth j (order r.swaps k) = weight source r.depth j k) ∧
    readSum sums j = columnSum (weight bank r.depth j)

theorem verify_spec {r : Request} {indices : Array Nat} {source bank sums : ByteArray}
    (ok : r.verify indices source bank sums = true) : r.Formed ∧ r.Packed indices source bank sums := by
  simp only [verify, Bool.and_eq_true, decide_eq_true_eq, countDown_eq, beq_iff_eq] at ok
  obtain ⟨⟨⟨formed, size, src, dst, out⟩, idx⟩, rows⟩ := ok
  refine ⟨formed, size, src, dst, out, ?_, ?_⟩
  · intro k
    have eq := idx k.val k.isLt
    rw [getElem?_pos indices _ (by omega), index_eq] at eq
    rw [getElem?_pos indices _ (by omega)]
    exact congrArg some eq
  · intro j hj
    obtain ⟨bytes, total⟩ := rows j hj
    constructor
    · intro k
      have eq := bytes k.val k.isLt
      rw [index_eq] at eq
      exact congrArg UInt8.toInt8 eq.symm
    · rw [total, rowSum_eq, Int.add_zero]
      rfl

/-- All concrete accesses are in range, including the last byte of a sum. -/
theorem Packed.in_bounds {r : Request} {indices : Array Nat} {source bank sums : ByteArray}
    (ok : r.Packed indices source bank sums) (j : Nat) (hj : j < r.widths.sum) (k : Fin r.depth) :
    j * r.depth + k.val < source.size ∧
    j * r.depth + (order r.swaps k).val < bank.size ∧ 4*j+3 < sums.size := by
  have le := Nat.mul_le_mul_right r.depth hj
  rw [Nat.succ_mul] at le
  obtain ⟨_, src, dst, sum, _⟩ := ok
  have := (order r.swaps k).isLt
  omega

def Correct (r : Request) : Prop :=
  r.Formed ∧ (List.ofFn (order (d := r.depth) r.swaps)).Perm (List.finRange r.depth) ∧
  ∀ (indices : Array Nat) (source bank sums : ByteArray),
    r.verify indices source bank sums = true →
    r.Packed indices source bank sums ∧
    ∀ (x : Index r.frame → Fin r.depth → UInt8) (z : UInt8)
      (a : Index r.frame) (i j : Nat) (hi : i < r.widths.length), j < r.widths[i] →
    let u := x a ∘ order r.swaps
    let w := weight source r.depth (r.original i j)
    let v := weight bank r.depth (r.packed i j)
    ∀ before total after : Schedule Int,
      dotInputs u w before → sumInputs w total → dotInputs (x a) v after →
      before.Exact Sum.add Sum.store32 ∧ total.Exact Sum.add Sum.store32 ∧
      after.Exact Sum.add Sum.store32 ∧
      execute z before (total.machine Sum.add Sum.store32) = affine u z w ∧
      execute z after (readSum sums (r.packed i j)) = affine u z w

theorem correct (r : Request) (formed : r.Formed) : r.Correct := by
  refine ⟨formed, order_perm _ _, ?_⟩
  intro indices source bank sums checked
  have data := (verify_spec checked).2
  refine ⟨data, ?_⟩
  intro x z a i j hi hj
  obtain ⟨same, lt⟩ := aligned formed i j hi hj
  obtain ⟨bytes, total⟩ := data.2.2.2.2.2 _ lt
  rw [same]
  exact preserved r.swaps (x a) z _ _ _ bytes total formed.2.2.1

end Request
end StableHLO.Gather
