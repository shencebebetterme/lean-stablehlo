import StableHLO.Guarantees

/-!
# Replacing a contiguous run by one broadcast

Follow original input axes through a run of transposes and broadcasts. A
reshape is a barrier. The composite describes one legal broadcast, even if
the final axis order is unsorted. The replacement works inside any larger
layout path and strictly decreases the operation count for runs of length
at least two.
-/

namespace StableHLO
variable {r s t u : Shape} {α : Type}

/-- Exact criterion for interchangeable broadcasts. For a nonempty output,
only singleton input axes can have different destinations. -/
theorem Broadcast.pull_eq_iff (a b : Broadcast s t) :
    (∀ j, a.pull j = b.pull j) ↔
      t.prod = 0 ∨ ∀ i, s.get i = 1 ∨ a.axis i = b.axis i := by
  constructor
  · intro hall
    by_cases hempty : t.prod = 0
    · exact .inl hempty
    right
    intro i
    by_cases one : s.get i = 1
    · exact .inl one
    right
    apply Classical.byContradiction
    intro ne
    have ht : 0 < t.prod := Nat.pos_of_ne_zero hempty
    have hd : 1 < t.get (a.axis i) := by
      have := (Index.decode t ⟨0, ht⟩ (a.axis i)).isLt
      have := (a.dims i).resolve_left one
      omega
    have eq := congrArg (fun x : Index s => (x i).val) (hall (Index.spike ht (a.axis i) hd))
    rw [Broadcast.pull_val, Broadcast.pull_val, ite_eq_right one, ite_eq_right one,
        Index.spike_val, Index.spike_val, ite_eq_left rfl, ite_eq_right (Ne.symm ne)] at eq
    contradiction
  · rintro (hempty | h) j
    · have := j.encode.isLt
      omega
    · exact a.same_sound b (decide_eq_true h) j

namespace Path

/-- Build the map without dropping identity steps. The transpose importer
represents a permutation by its inverse as an input-to-output map. -/
def composeAxes {s t : Shape} : Path s t → Option (Broadcast s t)
  | .done _ => some (.id _)
  | .cons (.axes a) p => p.composeAxes.map a.thenMap
  | .cons (.reshape _) _ => none

theorem composeAxes_iff (p : Path s t) :
    (∃ a, p.composeAxes = some a) ↔ p.AxesOnly := by
  induction p with
  | done => exact ⟨fun _ => trivial, fun _ => ⟨.id _, rfl⟩⟩
  | cons step p ih =>
    cases step with
    | reshape => simp [composeAxes, AxesOnly]
    | axes a =>
      rw [AxesOnly, ← ih]
      cases h : p.composeAxes <;> simp [composeAxes, h]

theorem composeAxes_pull (p : Path s t) (a : Broadcast s t)
    (h : p.composeAxes = some a) (j : Index t) : p.pull j = a.pull j := by
  induction p with
  | done =>
    simp [composeAxes] at h
    subst a
    exact (Broadcast.pull_id j).symm
  | cons step p ih =>
    cases step with
    | reshape => contradiction
    | axes b =>
      rw [composeAxes] at h
      cases hh : p.composeAxes with
      | none => rw [hh] at h; contradiction
      | some c =>
        simp only [hh, Option.map_some, Option.some.injEq] at h
        subst a
        simp only [pull, Step.pull, ih c hh, Broadcast.pull_thenMap]

/-- A competing dimension list is correct on every Boolean input exactly
under the empty/singleton exceptions in `Broadcast.pull_eq_iff`. -/
theorem fusion_iff (p : Path s t) (a b : Broadcast s t) (h : p.composeAxes = some a) :
    (∀ x : Tensor s Bool, p.run x = broadcastInDim b x) ↔
      t.prod = 0 ∨ ∀ i, s.get i = 1 ∨ a.axis i = b.axis i := by
  rw [← Broadcast.pull_eq_iff]
  change (∀ x : Tensor s Bool, p.run x = (cons (.axes b) (.done t)).run x) ↔ _
  rw [← reindex_iff_bool]
  simp only [composeAxes_pull p a h, pull, Step.pull, id_eq]

def append {r s t : Shape} : Path r s → Path s t → Path r t
  | .done _, q => q
  | .cons a p, q => .cons a (p.append q)

/-- Chunks can be combined in execution order. In particular a left-to-right
implementation agrees with the recursive map above. -/
theorem composeAxes_append (p : Path r s) (q : Path s t)
    (a : Broadcast r s) (b : Broadcast s t)
    (ha : p.composeAxes = some a) (hb : q.composeAxes = some b) :
    (p.append q).composeAxes = some (a.thenMap b) := by
  induction p with
  | done =>
    simp [composeAxes] at ha
    subst a
    exact hb
  | cons step p ih =>
    cases step with
    | reshape => contradiction
    | axes c =>
      cases hh : p.composeAxes with
      | none => simp [composeAxes, hh] at ha
      | some d =>
        simp only [composeAxes, hh, Option.map_some, Option.some.injEq] at ha
        subst a
        rw [append, composeAxes, ih q d b hh hb]
        rfl

theorem append_pull (p : Path r s) (q : Path s t) (j : Index t) :
    (p.append q).pull j = p.pull (q.pull j) := by
  induction p with
  | done => rfl
  | cons a p ih => simp only [append, pull, ih]

theorem append_length (p : Path r s) (q : Path s t) :
    (p.append q).length = p.length + q.length := by
  induction p with
  | done => simp [append, length]
  | cons a p ih => rw [append, length, ih, length]; omega

/-- A run may have arbitrary reshapes or other layout operations on either
side. No requirement that the surrounding maps be invertible is needed. -/
theorem fuse_in_context (pre : Path r s) (run : Path s t) (post : Path t u)
    (a : Broadcast s t) (h : run.composeAxes = some a) (x : Tensor r α) :
    (pre.append (run.append post)).run x = (pre.append (.cons (.axes a) post)).run x := by
  funext j
  simp only [Path.run, append_pull, composeAxes_pull run a h, pull, Step.pull]

theorem fuse_shorter (pre : Path r s) (run : Path s t) (post : Path t u)
    (a : Broadcast s t) (h : 2 ≤ run.length) :
    (pre.append (.cons (.axes a) post)).length < (pre.append (run.append post)).length := by
  rw [append_length, length, append_length, append_length]
  omega

end Path
end StableHLO
