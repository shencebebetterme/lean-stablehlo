import StableHLO.Check

/-!
# Normalization and decision guarantees

Fusing a path cannot add instructions. For chains consisting only of transpose
and broadcast_in_dim, normalization leaves at most one instruction, and the
checker reaches a decision even with a zero scan limit.
-/
namespace StableHLO.Path
variable {s t u : Shape}

theorem keep_length (a : Step s t) (p : Path t u) :
    (keep a p).length ≤ p.length + 1 := by
  unfold keep
  split
  · subst t
    split
    · exact Nat.le_succ _
    · exact Nat.le_refl _
  · exact Nat.le_refl _

theorem fuse_length (a : Step s t) (p : Path t u) :
    (fuse a p).length ≤ p.length + 1 := by
  cases p with
  | done => exact keep_length _ _
  | cons b p =>
    rw [fuse]
    split
    · next c _ => exact Nat.le.step (keep_length c p)
    · exact keep_length _ _

theorem normalize_length (p : Path s t) : p.normalize.length ≤ p.length := by
  induction p with
  | done => exact Nat.le_refl _
  | cons a p ih => exact Nat.le_trans (fuse_length a p.normalize) (Nat.succ_le_succ ih)

def AxesOnly {s t : Shape} : Path s t → Prop
  | .done _ => True
  | .cons (.axes _) p => p.AxesOnly
  | .cons (.reshape _) _ => False

private theorem keep_axes (a : Broadcast s t) :
    ∃ c, (keep (.axes a) (.done t)).axes? = some c := by
  unfold keep
  split
  · subst t
    split
    · exact ⟨.id _, rfl⟩
    · exact ⟨a, rfl⟩
  · exact ⟨a, rfl⟩

private theorem fuse_axes (a : Broadcast s t) (p : Path t u) (b : Broadcast t u)
    (h : p.axes? = some b) : ∃ c, (fuse (.axes a) p).axes? = some c := by
  cases p with
  | done => exact keep_axes a
  | cons head tail =>
    cases head <;> cases tail <;> simp [axes?] at h
    subst b
    exact keep_axes _

theorem normalize_axes (p : Path s t) (h : p.AxesOnly) :
    ∃ a, p.normalize.axes? = some a := by
  induction p with
  | done => exact ⟨.id _, rfl⟩
  | cons a p ih =>
    cases a with
    | reshape => contradiction
    | axes a =>
      obtain ⟨b, hb⟩ := ih h
      exact fuse_axes a p.normalize b hb

theorem normalize_axes_length (p : Path s t) (h : p.AxesOnly) :
    p.normalize.length ≤ 1 := by
  obtain ⟨a, ha⟩ := p.normalize_axes h
  generalize p.normalize = q at ha ⊢
  cases q with
  | done => exact Nat.zero_le _
  | cons head tail =>
    cases head <;> cases tail <;> simp [axes?] at ha
    exact Nat.le_refl _

/-- On pure axis paths the decision does not depend on the scan budget. -/
theorem check_axes_limit_irrelevant (p q : Path s t) (hp : p.AxesOnly) (hq : q.AxesOnly)
    (m n : Nat) : p.check q m = p.check q n := by
  obtain ⟨a, ha⟩ := p.normalize_axes hp
  obtain ⟨b, hb⟩ := q.normalize_axes hq
  simp only [check, inspect, ha, hb]

theorem check_axes_complete (p q : Path s t) (hp : p.AxesOnly) (hq : q.AxesOnly)
    (limit : Nat) : p.check q limit ≠ .unknown := by
  rw [check_axes_limit_irrelevant p q hp hq limit t.prod]
  exact p.check_complete_within_limit q t.prod (Nat.le_refl _)

/-- Instantiate a Boolean counterexample at any two distinct data values. -/
theorem check_distinguishes {α : Type} (p q : Path s t) (limit : Nat) (m : Method)
    (j : Index t) (h : p.check q limit = .different m j)
    (one zero : α) (hne : one ≠ zero) :
    ∃ x : Tensor s α, p.run x j ≠ q.run x j := by
  let choose := fun b : Bool => if b then one else zero
  let input := pulse (p.pull j)
  refine ⟨fun i => choose (input i), ?_⟩
  change choose (p.run input j) ≠ choose (q.run input j)
  have hw := p.check_different q limit m j h
  unfold input
  rw [hw.1, hw.2]
  exact hne

end StableHLO.Path
