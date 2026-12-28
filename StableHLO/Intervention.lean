import StableHLO.KVCache

/-!
# Isolating one influential output scalar in a deterministic pipeline

If two complete plans disagree on a discrete observation, swapping their
sites in order must cross a boundary. At that site, swap output elements
instead. Bisection works for any number of labels and without monotonicity.
These are hybrid executions with identical inputs to the chosen site.
No numerical properties of a particular backend are assumed.
-/

namespace StableHLO.Intervention
open KVCache
variable {α σ β : Type} {n : Nat}

/-- Locate an adjacent change in a finite, potentially nonmonotone sequence. -/
def seek [DecidableEq β] (f : Nat → β) (lo hi : Nat) : Nat :=
  if _h : lo + 1 < hi then
    let mid := (lo + hi) / 2
    if f lo = f mid then seek f mid hi else seek f lo mid
  else lo
termination_by hi - lo
decreasing_by all_goals omega

theorem seek_spec [DecidableEq β] (f : Nat → β) (lo hi : Nat)
    (ordered : lo ≤ hi) (diff : f lo ≠ f hi) :
    let i := seek f lo hi
    lo ≤ i ∧ i < hi ∧ f i = f lo ∧ f i ≠ f (i + 1) := by
  rw [seek]
  split
  · let mid := (lo + hi) / 2
    have bounds : lo < mid ∧ mid < hi := by unfold mid; omega
    by_cases eq : f lo = f mid
    · rw [ite_eq_left eq]
      have next := seek_spec f mid hi (Nat.le_of_lt bounds.2) (eq ▸ diff)
      exact ⟨Nat.le_trans (Nat.le_of_lt bounds.1) next.1, next.2.1, next.2.2.1.trans eq.symm, next.2.2.2⟩
    · rw [ite_eq_right eq]
      have next := seek_spec f lo mid (Nat.le_of_lt bounds.1) eq
      exact ⟨next.1, Nat.lt_trans next.2.1 bounds.2, next.2.2⟩
  · have h : lo ≠ hi := fun e => diff (congrArg f e)
    have step : hi = lo + 1 := by omega
    exact ⟨Nat.le_refl lo, by omega, rfl, step ▸ diff⟩
termination_by hi - lo
decreasing_by all_goals omega

/-- Take the first k values from the new output and the rest from the old one. -/
def mix (x y : Tape n α) (k : Nat) : Tape n α :=
  fun j => if j.val < k then y j else x j

theorem neighbors (x y : Tape n α) (i : Fin n) :
    mix x y i.val i = x i ∧ mix x y (i.val + 1) i = y i ∧
    ∀ j, j ≠ i → mix x y i.val j = mix x y (i.val + 1) j := by
  refine ⟨by simp [mix], by simp [mix], ?_⟩
  intro j h
  have neq : j.val ≠ i.val := fun e => h (Fin.ext e)
  have eq : j.val < i.val ↔ j.val < i.val + 1 := by omega
  simp only [mix, eq]

theorem scalar [DecidableEq β] (observe : Tape n α → β) (x y : Tape n α)
    (diff : observe x ≠ observe y) :
    ∃ i : Fin n, i.val = seek (fun k => observe (mix x y k)) 0 n ∧
      x i ≠ y i ∧ observe (mix x y i.val) ≠ observe (mix x y (i.val + 1)) := by
  have start : mix x y 0 = x := by funext j; simp [mix]
  have stop : mix x y n = y := by funext j; simp [mix, j.isLt]
  have edge := seek_spec (fun k => observe (mix x y k)) 0 n (Nat.zero_le n)
    (by simpa only [start, stop] using diff)
  let i : Fin n := ⟨_, edge.2.1⟩
  refine ⟨i, rfl, ?_, edge.2.2.2⟩
  intro eq
  apply edge.2.2.2
  apply congrArg observe
  funext j
  obtain ⟨old, new, same⟩ := neighbors x y i
  by_cases h : j = i
  · exact h.symm ▸ (old.trans (eq.trans new.symm))
  exact same j h

structure Site (σ α : Type) where
  size : Nat
  original : σ → Tape size α
  grouped : σ → Tape size α
  resume : σ → Tape size α → σ

def run (grouped : Bool) : List (Site σ α) → σ → σ
  | [], s => s
  | op :: ops, s =>
    run grouped ops (op.resume s ((if grouped then op.grouped else op.original) s))

theorem run_append (grouped : Bool) (xs ys : List (Site σ α)) (s : σ) :
    run grouped (xs ++ ys) s = run grouped ys (run grouped xs s) := by
  induction xs generalizing s with
  | nil => rfl
  | cons x xs ih => simp only [List.cons_append, run, ih]

def hybrid (ops : List (Site σ α)) (s : σ) (k : Nat) : σ :=
  run false (ops.drop k) (run true (ops.take k) s)

/-- The model corresponds to a deterministic fixed-shape network. State
    contains everything the suffix needs, including any skip connections.
    An endpoint discrepancy implies that two adjacent hybrids at one site
    disagree, with exactly one scalar changed by 'neighbors'. -/
theorem isolate [DecidableEq β] (observe : σ → β) (ops : List (Site σ α)) (s : σ)
    (diff : observe (run false ops s) ≠ observe (run true ops s)) :
    ∃ (prior : List (Site σ α)) (op : Site σ α) (rest : List (Site σ α)),
      ops = prior ++ op :: rest ∧
      prior.length = seek (fun k => observe (hybrid ops s k)) 0 ops.length ∧
      let input := run true prior s
      let finish := fun v => observe (run false rest (op.resume input v))
      let x := op.original input
      let y := op.grouped input
      ∃ i : Fin op.size, i.val = seek (fun k => finish (mix x y k)) 0 op.size ∧
        x i ≠ y i ∧ finish (mix x y i.val) ≠ finish (mix x y (i.val + 1)) := by
  let f := fun k => observe (hybrid ops s k)
  have edge := seek_spec f 0 ops.length (Nat.zero_le _) (by simpa [f, hybrid, run])
  let k := seek f 0 ops.length
  have bound : k < ops.length := edge.2.1
  let op := ops[k]
  let prior := ops.take k
  let rest := ops.drop (k + 1)
  have decomp : ops = prior ++ op :: rest := by
    rw [show op :: rest = ops.drop k from (List.drop_eq_getElem_cons bound).symm]
    exact (List.take_append_drop k ops).symm
  refine ⟨prior, op, rest, decomp, List.length_take_of_le (Nat.le_of_lt bound), ?_⟩
  intro input finish x y
  refine scalar finish x y ?_
  have changed : f k ≠ f (k + 1) := edge.2.2.2
  have left : ops.drop k = op :: rest := List.drop_eq_getElem_cons bound
  have right : ops.take (k + 1) = prior ++ [op] := by
    rw [List.take_add_one, List.getElem?_eq_getElem bound]
    rfl
  simpa only [f, hybrid, left, right, run_append, run, Bool.false_eq_true,
    ↓reduceIte, prior, rest] using changed

end StableHLO.Intervention
