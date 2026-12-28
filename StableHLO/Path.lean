import StableHLO.Witness

/-!
# A shape-indexed language and its optimizer

A path denotes a linear SSA use chain. An instruction of type `Step s t` can
only be followed by one whose operand has shape `t`. All optimizations operate
on the reindexing functions, so their correctness is independent of element
types and floating-point arithmetic.
-/
namespace StableHLO
variable {s t u v : Shape} {α : Type}

inductive Step : Shape → Shape → Type where
  | axes {s t : Shape} (a : Broadcast s t) : Step s t
  | reshape {s t : Shape} (h : s.prod = t.prod) : Step s t

namespace Step

def pull : Step s t → Index t → Index s
  | .axes p => p.pull
  | .reshape h => Index.reshape h

def merge : Step s t → Step t u → Option (Step s u)
  | .axes p, .axes q => some (.axes (p.thenMap q))
  | .reshape h, .reshape k => some (.reshape (h.trans k))
  | _, _ => none

theorem merge_sound (p : Step s t) (q : Step t u) (r : Step s u)
    (h : p.merge q = some r) (j : Index u) : p.pull (q.pull j) = r.pull j := by
  cases p <;> cases q <;> simp [merge] at h <;> subst r
  · exact Broadcast.pull_thenMap _ _ j
  · rename_i h₁ h₂
    exact Index.reshape_comp h₁ h₂ j

def same : Step s t → Step s t → Bool
  | .axes p, .axes q => p.same q
  | .reshape _, .reshape _ => true
  | _, _ => false

theorem same_sound (p q : Step s t) (h : p.same q = true) (j : Index t) :
    p.pull j = q.pull j := by
  cases p <;> cases q <;> simp [same] at h
  · exact Broadcast.same_sound _ _ h j
  · rfl

def identity : Step s s → Bool
  | .axes p => p.same (.id s)
  | .reshape _ => true

theorem identity_sound (p : Step s s) (h : p.identity = true) (j : Index s) :
    p.pull j = j := by
  cases p with
  | axes a => exact (a.same_sound _ h j).trans (Broadcast.pull_id j)
  | reshape => exact Index.reshape_id j

end Step

inductive Path : Shape → Shape → Type where
  | done (s : Shape) : Path s s
  | cons {s t u : Shape} (head : Step s t) (tail : Path t u) : Path s u

namespace Path

/-- Read addresses flow from output back to input, opposite to data flow. -/
def pull {s t : Shape} : Path s t → Index t → Index s
  | .done _ => id
  | .cons a p => fun j => a.pull (p.pull j)

def run (p : Path s t) (x : Tensor s α) : Tensor t α := fun j => x (p.pull j)

def length {s t : Shape} : Path s t → Nat
  | .done _ => 0
  | .cons _ p => p.length + 1

def keep (a : Step s t) (p : Path t u) : Path s u :=
  if h : s = t then
    if (h ▸ a : Step t t).identity then h.symm ▸ p else .cons a p
  else .cons a p

theorem keep_pull (a : Step s t) (p : Path t u) (j : Index u) :
    (keep a p).pull j = a.pull (p.pull j) := by
  unfold keep
  split
  · subst t
    split
    · next h => exact (a.identity_sound h (p.pull j)).symm
    · rfl
  · rfl

def fuse (a : Step s t) : Path t u → Path s u
  | .done _ => keep a (.done _)
  | .cons b p =>
    match a.merge b with
    | some c => keep c p
    | none => keep a (.cons b p)

theorem fuse_pull (a : Step s t) (p : Path t u) (j : Index u) :
    (fuse a p).pull j = a.pull (p.pull j) := by
  cases p with
  | done => exact keep_pull _ _ _
  | cons b p =>
    rw [fuse]
    split
    · next c h => exact (keep_pull _ _ _).trans (Step.merge_sound a b c h (p.pull j)).symm
    · exact keep_pull _ _ _

/-- One backward pass fuses adjacent reshapes or axis maps and drops identities. -/
def normalize {s t : Shape} : Path s t → Path s t
  | .done _ => .done _
  | .cons a p => fuse a p.normalize

@[simp] theorem normalize_pull (p : Path s t) (j : Index t) :
    p.normalize.pull j = p.pull j := by
  induction p with
  | done => rfl
  | cons a p ih => rw [normalize, fuse_pull, ih, pull]

theorem normalize_sound (p : Path s t) (x : Tensor s α) :
    p.normalize.run x = p.run x := by
  funext j
  exact congrArg x (p.normalize_pull j)

def same {s t : Shape} : Path s t → Path s t → Bool
  | .done _, .done _ => true
  | .cons (t := u) a p, .cons (t := v) b q =>
    if h : u = v then (h ▸ a : Step _ v).same b && (h ▸ p : Path v _).same q
    else false
  | _, _ => false

theorem same_sound (p q : Path s t) (h : p.same q = true) (j : Index t) :
    p.pull j = q.pull j := by
  induction p with
  | done =>
    cases q with
    | done => rfl
    | cons => contradiction
  | @cons s u t a p ih =>
    cases q with
    | done => contradiction
    | @cons _ v _ b q =>
      rw [same] at h
      split at h
      · subst v
        obtain ⟨ha, hp⟩ := Bool.and_eq_true_iff.mp h
        exact (congrArg a.pull (ih q hp j)).trans (a.same_sound b ha (q.pull j))
      · contradiction

/-- The identity path is the identity axis map. -/
def axes? : Path s t → Option (Broadcast s t)
  | .done s => some (.id s)
  | .cons (.axes a) (.done _) => some a
  | _ => none

theorem axes_pull (p : Path s t) (a : Broadcast s t) (h : p.axes? = some a) (j : Index t) :
    p.pull j = a.pull j := by
  cases p with
  | done => simp [axes?] at h; subst a; exact (Broadcast.pull_id j).symm
  | cons h' p =>
    cases h' <;> cases p <;> simp [axes?] at h
    subst a
    rfl

end Path
end StableHLO
