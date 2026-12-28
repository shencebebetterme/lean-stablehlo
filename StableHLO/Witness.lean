import StableHLO.Axes

/-!
# Exact comparison of two axis maps

A nonempty output space needs at most one nonzero coordinate to distinguish
two different maps. A single input pulse then distinguishes the two outputs.
No enumeration proportional to tensor size is necessary.
-/
namespace StableHLO
variable {s t : Shape}

def Index.spike (h : 0 < t.prod) (d : Axis t) (hd : 1 < t.get d) : Index t :=
  fun j => if he : j = d then ⟨1, by rw [he]; exact hd⟩
    else ⟨0, Nat.lt_of_le_of_lt (Nat.zero_le _) ((decode t ⟨0, h⟩ j).isLt)⟩

theorem Index.spike_val (h : 0 < t.prod) (d : Axis t) (hd : 1 < t.get d) (i : Axis t) :
    (spike h d hd i).val = if i = d then 1 else 0 := by
  unfold spike
  split <;> rfl

namespace Broadcast

/-- A failed comparison produces an actual result index at which the two
input indices differ. -/
def witness (p q : Broadcast s t) : Option (Index t) := do
  if ht : 0 < t.prod then
    let i ← (List.finRange s.length).find? fun k => decide (s.get k ≠ 1 ∧ p.axis k ≠ q.axis k)
    if hd : 1 < t.get (p.axis i) then
      some (Index.spike ht (p.axis i) hd)
    else none
  else none

theorem witness_some (p q : Broadcast s t) (j : Index t)
    (h : p.witness q = some j) : p.pull j ≠ q.pull j := by
  unfold witness at h
  split at h
  · next ht =>
      cases hfind : (List.finRange s.length).find?
        (fun k => decide (s.get k ≠ 1 ∧ p.axis k ≠ q.axis k)) with
      | none => rw [hfind] at h; contradiction
      | some i =>
        rw [hfind] at h
        dsimp only [bind, Option.bind] at h
        split at h
        · next hd =>
          have hfi := List.find?_some hfind
          have hw : s.get i ≠ 1 ∧ p.axis i ≠ q.axis i := of_decide_eq_true hfi
          obtain rfl := Option.some.inj h
          intro heq
          have hi := congrArg (fun f : Index s => (f i).val) heq
          rw [pull_val, pull_val, ite_eq_right hw.1, ite_eq_right hw.1,
            Index.spike_val, Index.spike_val, ite_eq_left rfl, ite_eq_right (Ne.symm hw.2)] at hi
          contradiction
        · contradiction
  · contradiction

theorem witness_none (p q : Broadcast s t) (h : p.witness q = none) (j : Index t) :
    p.pull j = q.pull j := by
  have ht : 0 < t.prod := Nat.lt_of_le_of_lt (Nat.zero_le _) j.encode.isLt
  unfold witness at h
  rw [dite_eq_left ht] at h
  cases hfind : (List.finRange s.length).find?
    (fun k => decide (s.get k ≠ 1 ∧ p.axis k ≠ q.axis k)) with
  | none =>
    apply same_sound
    apply decide_eq_true
    intro i
    apply Classical.or_iff_not_imp_left.mpr
    intro hi
    apply Classical.byContradiction
    intro hne
    exact (List.find?_eq_none.mp hfind i (List.mem_finRange i)) (decide_eq_true ⟨hi, hne⟩)
  | some i =>
    have hfi := List.find?_some hfind
    have hw : s.get i ≠ 1 ∧ p.axis i ≠ q.axis i := of_decide_eq_true hfi
    have he := (p.dims i).resolve_left hw.1
    have hp := (j (p.axis i)).isLt
    have hd : 1 < t.get (p.axis i) := by omega
    rw [hfind] at h
    dsimp only [bind, Option.bind] at h
    rw [dite_eq_left hd] at h
    contradiction

theorem witness_none_iff (p q : Broadcast s t) :
    p.witness q = none ↔ ∀ j : Index t, p.pull j = q.pull j := by
  refine ⟨p.witness_none q, ?_⟩
  intro h
  cases hw : p.witness q with
  | none => rfl
  | some i => exact False.elim (p.witness_some q i hw (h i))

end Broadcast
end StableHLO
