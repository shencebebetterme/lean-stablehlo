import StableHLO.Path

/-!
# A translation validator for static layout chains

The checker first compares fused paths. Pure axis maps admit a complete
symbolic decision, with a small counterexample if they disagree. For remaining
cases it inspects a bounded prefix of output *indices*, never tensor values.
A successful prefix alone is insufficient for an equivalence verdict.
-/
namespace StableHLO
variable {s t : Shape} {α : Type}

inductive Method where
  | normalize
  | axes
  | scan
  deriving Repr, DecidableEq

inductive Verdict (t : Shape) where
  | equivalent (usingMethod : Method)
  | different (usingMethod : Method) (atOutput : Index t)
  | unknown

namespace Path

/-- A single distinguished input can witness non-equivalence. -/
def pulse (i : Index s) : Tensor s Bool := fun k => decide (i.encode = k.encode)

theorem pulse_separates (p q : Path s t) (j : Index t) (h : p.pull j ≠ q.pull j) :
    p.run (pulse (p.pull j)) j = true ∧ q.run (pulse (p.pull j)) j = false := by
  simp [run, pulse, Index.encode_injective, h]

theorem reindex_iff_bool (p q : Path s t) :
    (∀ j, p.pull j = q.pull j) ↔ (∀ x : Tensor s Bool, p.run x = q.run x) := by
  constructor
  · intro h x
    funext j
    exact congrArg x (h j)
  · intro h j
    apply Classical.byContradiction
    intro hne
    have hp := p.pulse_separates q j hne
    rw [h] at hp
    exact Bool.noConfusion (hp.1.symm.trans hp.2)

/-- Tail recursive bounded search. A row-major offset is converted to an
in-bounds index before the pullbacks are evaluated. -/
def scan (p q : Path s t) : Nat → Nat → Option (Index t)
  | 0, _ => none
  | fuel + 1, k =>
    if h : k < t.prod then
      let j := Index.decode t ⟨k, h⟩
      if (p.pull j).encode = (q.pull j).encode then scan p q fuel (k + 1)
      else some j
    else none

theorem scan_some (p q : Path s t) (fuel start : Nat) (j : Index t)
    (h : p.scan q fuel start = some j) : p.pull j ≠ q.pull j := by
  induction fuel generalizing start with
  | zero => contradiction
  | succ fuel ih =>
    rw [scan] at h
    split at h
    · dsimp only at h
      split at h
      · exact ih _ h
      · next hne =>
        obtain rfl := Option.some.inj h
        exact fun he => hne (congrArg Index.encode he)
    · contradiction

theorem scan_none (p q : Path s t) (fuel start : Nat) (j : Index t)
    (h : p.scan q fuel start = none)
    (lo : start ≤ j.encode.val) (hi : j.encode.val < start + fuel) :
    p.pull j = q.pull j := by
  induction fuel generalizing start with
  | zero => omega
  | succ fuel ih =>
    rw [scan] at h
    split at h
    · dsimp only at h
      split at h
      · next hsame =>
        by_cases he : start = j.encode.val
        · subst start
          rw [Index.decode_encode] at hsame
          exact (Index.encode_injective _ _).mp hsame
        · exact ih _ h (by omega) (by omega)
      · contradiction
    · have := j.encode.isLt
      omega

def inspect (p q : Path s t) (limit : Nat) : Verdict t :=
  if p.same q then .equivalent .normalize
  else match p.axes?, q.axes? with
    | some a, some b =>
      match a.witness b with
      | none => .equivalent .axes
      | some j => .different .axes j
    | _, _ =>
      match p.scan q limit 0 with
      | some j => .different .scan j
      | none => if t.prod ≤ limit then .equivalent .scan else .unknown

/-- The exact postcondition for each result. An inconclusive answer is allowed
only above the limit, and only when no mismatch was found in the prefix. -/
def Valid (p q : Path s t) (limit : Nat) : Verdict t → Prop
  | .equivalent _ => ∀ j, p.pull j = q.pull j
  | .different _ j => p.pull j ≠ q.pull j
  | .unknown => limit < t.prod ∧ ∀ j : Index t, j.encode.val < limit → p.pull j = q.pull j

theorem inspect_valid (p q : Path s t) (limit : Nat) :
    Valid p q limit (inspect p q limit) := by
  unfold inspect
  split
  · next h => exact same_sound p q h
  · split
    · next a b ha hb =>
      split
      · next hw =>
        intro j
        exact (p.axes_pull a ha j).trans ((a.witness_none b hw j).trans (q.axes_pull b hb j).symm)
      · next j hw =>
        intro he
        exact a.witness_some b j hw ((p.axes_pull a ha j).symm.trans
          (he.trans (q.axes_pull b hb j)))
    · split
      · next j h => exact p.scan_some q limit 0 j h
      · next h =>
        split
        · next hlimit =>
          intro j
          have := j.encode.isLt
          exact p.scan_none q limit 0 j h (Nat.zero_le _) (by omega)
        · next hlimit =>
          exact ⟨Nat.lt_of_not_ge hlimit, fun j hj =>
            p.scan_none q limit 0 j h (Nat.zero_le _) (by omega)⟩

def check (p q : Path s t) (limit : Nat) : Verdict t :=
  inspect p.normalize q.normalize limit

theorem check_valid (p q : Path s t) (limit : Nat) :
    Valid p q limit (check p q limit) := by
  have h := inspect_valid p.normalize q.normalize limit
  change Valid _ _ _ (check p q limit) at h
  generalize check p q limit = verdict at h ⊢
  cases verdict <;> simpa only [Valid, normalize_pull] using h

/-- Every accepted rewrite preserves every element of every tensor. -/
theorem check_equivalent (p q : Path s t) (limit : Nat) (m : Method)
    (h : p.check q limit = .equivalent m) (x : Tensor s α) :
    p.run x = q.run x := by
  have hv := p.check_valid q limit
  rw [h] at hv
  funext j
  exact congrArg x (hv j)

/-- The witness returned to an engineer distinguishes the two programs
on a one-hot Boolean tensor; the same construction works with 0 and 1. -/
theorem check_different (p q : Path s t) (limit : Nat) (m : Method) (j : Index t)
    (h : p.check q limit = .different m j) :
    p.run (pulse (p.pull j)) j = true ∧ q.run (pulse (p.pull j)) j = false := by
  have hv := p.check_valid q limit
  rw [h] at hv
  exact p.pulse_separates q j hv

theorem check_complete_within_limit (p q : Path s t) (limit : Nat) (h : t.prod ≤ limit) :
    p.check q limit ≠ .unknown := by
  intro he
  have hv := p.check_valid q limit
  rw [he, Valid] at hv
  exact Nat.not_lt_of_le h hv.1

end Path
end StableHLO
