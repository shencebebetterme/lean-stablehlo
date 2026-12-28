import StableHLO.Index

/-!
# Axis reindexing

`transpose` lists input axes in **output** order. `broadcast_in_dim` lists
output axes in **input** order. The latter also broadcasts axes of size one.
The shared pullback below lets us compose them without permuting data.
-/

namespace StableHLO
variable {s t u : Shape} {α : Type}

/-- An injective, shape-compatible map from operand axes to result axes. -/
structure Broadcast (s t : Shape) where
  axis : Axis s → Axis t
  unique : ∀ i j, axis i = axis j → i = j
  dims : ∀ i, s.get i = 1 ∨ s.get i = t.get (axis i)

/-- A permutation is presented in StableHLO's convention, with a checked inverse. -/
structure Permutation (s t : Shape) where
  perm : Axis t → Axis s
  inv : Axis s → Axis t
  left : ∀ i, perm (inv i) = i
  right : ∀ j, inv (perm j) = j
  dims : ∀ j, t.get j = s.get (perm j)

namespace Broadcast

def id (s : Shape) : Broadcast s s :=
  ⟨fun i => i, fun _ _ h => h, fun _ => Or.inr rfl⟩

def thenMap (p : Broadcast s t) (q : Broadcast t u) : Broadcast s u where
  axis i := q.axis (p.axis i)
  unique i j h := p.unique i j (q.unique _ _ h)
  dims i := by
    rcases p.dims i with h | h
    · exact Or.inl h
    · rw [h]
      exact q.dims (p.axis i)

/-- Coordinate at the source. A singleton axis always reads position zero. -/
def pull (p : Broadcast s t) (j : Index t) : Index s := fun i =>
  if h : s.get i = 1 then ⟨0, by omega⟩
  else (j (p.axis i)).cast ((p.dims i).resolve_left h).symm

theorem pull_val (p : Broadcast s t) (j : Index t) (i : Axis s) :
    (p.pull j i).val = if s.get i = 1 then 0 else (j (p.axis i)).val := by
  unfold pull
  split <;> rfl

@[simp] theorem pull_id (j : Index s) : (id s).pull j = j := by
  funext i
  apply Fin.ext
  rw [pull_val]
  split
  · have := (j i).isLt
    omega
  · rfl

theorem pull_thenMap (p : Broadcast s t) (q : Broadcast t u) (j : Index u) :
    p.pull (q.pull j) = (p.thenMap q).pull j := by
  funext i
  apply Fin.ext
  rw [pull_val, pull_val, pull_val]
  by_cases h : s.get i = 1
  · rw [ite_eq_left h, ite_eq_left h]
  · have ht : t.get (p.axis i) ≠ 1 := by
      rw [← (p.dims i).resolve_left h]
      exact h
    rw [ite_eq_right h, ite_eq_right ht, ite_eq_right h]
    rfl

/-- Differences at singleton input axes cannot affect the value read. -/
def same (p q : Broadcast s t) : Bool :=
  decide (∀ i, s.get i = 1 ∨ p.axis i = q.axis i)

theorem same_sound (p q : Broadcast s t) (h : p.same q = true) (j : Index t) :
    p.pull j = q.pull j := by
  have hs := of_decide_eq_true h
  funext i
  apply Fin.ext
  rw [pull_val, pull_val]
  rcases hs i with h | h
  · rw [ite_eq_left h, ite_eq_left h]
  · rw [h]

end Broadcast

namespace Permutation

def reverse (p : Permutation s t) : Permutation t s where
  perm := p.inv
  inv := p.perm
  left := p.right
  right := p.left
  dims i := by rw [p.dims, p.left]

def thenPerm (p : Permutation s t) (q : Permutation t u) : Permutation s u where
  perm i := p.perm (q.perm i)
  inv i := q.inv (p.inv i)
  left i := by rw [q.left, p.left]
  right i := by rw [p.right, q.right]
  dims j := by rw [q.dims, p.dims]

def asBroadcast (p : Permutation s t) : Broadcast s t where
  axis := p.inv
  unique i j h := by simpa [p.left] using congrArg p.perm h
  dims i := Or.inr (p.reverse.dims i)

def pull (p : Permutation s t) (j : Index t) : Index s := p.asBroadcast.pull j

/-- The defining relation from StableHLO `transpose`, for every result axis. -/
theorem pull_perm (p : Permutation s t) (j : Index t) (d : Axis t) :
    (p.pull j (p.perm d)).val = (j d).val := by
  rw [pull, Broadcast.pull_val]
  change (if s.get (p.perm d) = 1 then 0 else (j (p.inv (p.perm d))).val) = _
  rw [p.right, ← p.dims]
  split
  · have := (j d).isLt
    omega
  · rfl

theorem pull_inv (p : Permutation s t) (j : Index t) (i : Axis s) :
    (p.pull j i).val = (j (p.inv i)).val := by
  have h := p.pull_perm j (p.inv i)
  rw [p.left] at h
  exact h

theorem pull_reverse (p : Permutation s t) (i : Index s) :
    p.pull (p.reverse.pull i) = i := by
  funext d
  apply Fin.ext
  rw [pull_inv]
  exact p.reverse.pull_perm i d

theorem pull_thenPerm (p : Permutation s t) (q : Permutation t u) (j : Index u) :
    p.pull (q.pull j) = (p.thenPerm q).pull j :=
  Broadcast.pull_thenMap p.asBroadcast q.asBroadcast j

end Permutation

def broadcastInDim (p : Broadcast s t) (x : Tensor s α) : Tensor t α :=
  fun j => x (p.pull j)

def transpose (p : Permutation s t) (x : Tensor s α) : Tensor t α :=
  fun j => x (p.pull j)

theorem broadcast_broadcast (p : Broadcast s t) (q : Broadcast t u) (x : Tensor s α) :
    broadcastInDim q (broadcastInDim p x) = broadcastInDim (p.thenMap q) x := by
  funext i
  exact congrArg x (p.pull_thenMap q i)

theorem transpose_broadcast (p : Broadcast s t) (q : Permutation t u) (x : Tensor s α) :
    transpose q (broadcastInDim p x) = broadcastInDim (p.thenMap q.asBroadcast) x :=
  broadcast_broadcast p q.asBroadcast x

theorem broadcast_transpose (p : Permutation s t) (q : Broadcast t u) (x : Tensor s α) :
    broadcastInDim q (transpose p x) = broadcastInDim (p.asBroadcast.thenMap q) x :=
  broadcast_broadcast p.asBroadcast q x

theorem transpose_transpose (p : Permutation s t) (q : Permutation t u) (x : Tensor s α) :
    transpose q (transpose p x) = transpose (p.thenPerm q) x := by
  funext i
  exact congrArg x (p.pull_thenPerm q i)

theorem transpose_inverse (p : Permutation s t) (x : Tensor s α) :
    transpose p.reverse (transpose p x) = x := by
  funext i
  exact congrArg x (p.pull_reverse i)

end StableHLO
