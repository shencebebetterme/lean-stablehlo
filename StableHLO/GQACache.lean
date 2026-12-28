import StableHLO.GQA

/-!
# Concrete obligations for incremental GQA cache updates

The physical program returns two fixed-capacity arrays. Only the live
prefix may be passed on to attention. The source rebuilds every head
from the compact buffer. The target only expands the incoming block.
-/

namespace StableHLO.GQA
open KVCache

structure CacheRequest where
  batch : Nat
  heads : Nat
  groups : Nat
  capacity : Nat
  width : Nat
  step : Nat
  layout : Route

namespace CacheRequest

def Formed (r : CacheRequest) : Prop :=
  0 < r.batch ∧ 0 < r.heads ∧ 0 < r.groups ∧ 0 < r.width ∧
  0 < r.step ∧ r.step ≤ r.capacity ∧ r.capacity ≤ 2147483647

instance (r : CacheRequest) : Decidable r.Formed := by unfold Formed; infer_instance

abbrev Raw (r : CacheRequest) (α : Type) := Frame r.batch r.heads r.width α
abbrev Expanded (r : CacheRequest) (α : Type) :=
  Frame r.batch (r.heads * r.groups) r.width α
abbrev Storage (r : CacheRequest) (α : Type) :=
  State r.capacity (r.Raw α) (r.Expanded α)

def view (r : CacheRequest) {α : Type} (layout : Route) : r.Raw α → r.Expanded α :=
  expand layout r.groups

/-- Both executions must yield exactly the logical concatenation and its
    grouped expansion on all live slots. No comparison of unused slots. -/
def Correct (r : CacheRequest) : Prop :=
  r.Formed ∧ ∀ (α : Type) (s : r.Storage α) (history : List (r.Raw α))
    (x : Tape r.step (r.Raw α)),
    s.Valid (r.view .grouped) history → s.live + r.step ≤ r.capacity →
    ∃ source target,
      s.advance .rebuild (r.view .grouped) ⟨r.step, x⟩ = some source ∧
      s.advance .incremental (r.view r.layout) ⟨r.step, x⟩ = some target ∧
      source.Valid (r.view .grouped) (history ++ List.ofFn x) ∧
      target.Valid (r.view .grouped) (history ++ List.ofFn x)

theorem correct (r : CacheRequest)
    (ok : r.Formed ∧ r.layout.Compatible r.heads r.groups) : r.Correct := by
  refine ⟨ok.1, ?_⟩
  intro α s history x prior fits
  have route : r.view (α := α) r.layout = r.view .grouped := expand_eq _ ok.2
  rw [route]
  obtain ⟨a, ha, va⟩ := prior.step .rebuild ⟨r.step, x⟩ fits
  obtain ⟨b, hb, vb⟩ := prior.step .incremental ⟨r.step, x⟩ fits
  exact ⟨a, b, ha, hb, va, vb⟩

/-- Instantiates the trace invariant with any sequence of prefill, decode
    and other block sizes in the same physical cache geometry. -/
theorem trace (r : CacheRequest) (ok : r.layout.Compatible r.heads r.groups)
    {α : Type} {s : r.Storage α} {history : List (r.Raw α)}
    (prior : s.Valid (r.view .grouped) history) (blocks : List (Block (r.Raw α)))
    (fits : s.live + (blocks.map Block.items).flatten.length ≤ r.capacity) :
    ∃ next,
      s.run .incremental (r.view r.layout) blocks = some next ∧
      next.Valid (r.view .grouped) (history ++ (blocks.map Block.items).flatten) := by
  have route : r.view (α := α) r.layout = r.view .grouped := expand_eq _ ok
  rw [route]
  exact prior.trace .incremental blocks fits

def Different (r : CacheRequest) : Prop :=
  ∃ (s : r.Storage Bool) (x : Tape r.step (r.Raw Bool)) (source target : r.Storage Bool)
    (i : Fin r.capacity) (batch : Fin r.batch) (q : Fin (r.heads * r.groups))
    (col : Fin r.width),
    s.Valid (r.view .grouped) [] ∧ s.live + r.step ≤ r.capacity ∧
    s.advance .rebuild (r.view .grouped) ⟨r.step, x⟩ = some source ∧
    s.advance .incremental (r.view r.layout) ⟨r.step, x⟩ = some target ∧
    i.val < r.step ∧ q.val = 1 ∧
    source.expanded i batch q col = true ∧ target.expanded i batch q col = false

theorem different (r : CacheRequest)
    (bad : r.Formed ∧ ¬r.layout.Compatible r.heads r.groups) : r.Different := by
  obtain ⟨⟨hb, hh, hg, hd, hs, fit, _⟩, bad⟩ := bad
  unfold Route.Compatible at bad
  have wrong : r.layout = .tiled := by
    cases h : r.layout with
    | grouped => exact False.elim (bad (.inl h))
    | tiled => rfl
  have a : 1 < r.heads := by omega
  have b : 1 < r.groups := by omega
  let q : Fin (r.heads * r.groups) := ⟨1, Route.one_lt a b⟩
  let i : Fin r.capacity := ⟨0, by omega⟩
  let s : r.Storage Bool := ⟨0, fun _ _ _ _ => false, fun _ _ _ _ => false⟩
  let x : Tape r.step (r.Raw Bool) := fun t batch head k =>
    decide (t.val = 0 ∧ batch.val = 0 ∧ head.val = 0 ∧ k.val = 0)
  have valid (layout : Route) : s.Valid (r.view layout) [] := State.empty _ _ _
  have fits : s.live + r.step ≤ r.capacity := by simpa [s]
  obtain ⟨src, hsrc, vs⟩ := (valid .grouped).step .rebuild ⟨r.step, x⟩ fits
  obtain ⟨dst, hdst, vt⟩ := (valid r.layout).step .incremental ⟨r.step, x⟩ fits
  refine ⟨s, x, src, dst, i, ⟨0, hb⟩, q, ⟨0, hd⟩, valid _, fits, hsrc, hdst, hs, rfl, ?_⟩
  have first := vs.2.2.2 i (by simpa [i])
  have second := vt.2.2.2 i (by simpa [i])
  simp only [List.getElem_map, List.nil_append, Block.items, List.getElem_ofFn] at first second
  rw [first, second, wrong]
  have he : (outer q).val = 0 := (Route.wrong_at_one a b).1
  have ht : ((Route.tiled.split q).1).val = 1 := (Route.wrong_at_one a b).2
  simp only [view, expand]
  change x _ _ (outer q) _ = true ∧ x _ _ (Route.tiled.split q).1 _ = false
  simp [x, he, ht, i]

theorem Different.refutes {r : CacheRequest} (witness : r.Different) : ¬r.Correct := by
  obtain ⟨s, x, src, dst, i, b, q, d, valid, fits, a, z, hi, _, yes, no⟩ := witness
  intro ok
  obtain ⟨left, right, ha, hz, hl, hr⟩ := ok.2 _ s [] x valid fits
  obtain rfl := Option.some.inj (a.symm.trans ha)
  obtain rfl := Option.some.inj (z.symm.trans hz)
  have eq := (hl.2.2.2 i (by simpa using hi)).trans (hr.2.2.2 i (by simpa using hi)).symm
  rw [eq, no] at yes
  contradiction

theorem correct_iff (r : CacheRequest) :
    r.Correct ↔ r.Formed ∧ r.layout.Compatible r.heads r.groups := by
  refine ⟨fun ok => ⟨ok.1, ?_⟩, r.correct⟩
  exact Classical.byContradiction fun bad => (r.different ⟨ok.1, bad⟩).refutes ok

end CacheRequest
end StableHLO.GQA
