import StableHLO.GQA
import StableHLO.Dot

/-!
# Removing head replication from the two attention products

The same rule covers scaled QKᵀ and probability × V. Split the query
head axis, batch only over [batch, KV], and leave the group as a free
axis. The result identifies every ordered operand pair. It does not
equate different floating-point evaluators selected by a backend.
-/

namespace StableHLO.GQA
variable {b h g m n d : Nat} {α β γ : Type}

theorem reshape_merge {s : Shape} (batch : Fin b) (head : Fin h) (group : Fin g)
    (rest : Index s) :
    Index.reshape (shape b h g s).symm
        (Index.cons batch (Index.cons head (Index.cons group rest))) =
      Index.cons batch (Index.cons (flatten head group) rest) := by
  have hx := reshape_head batch (flatten head group) rest
  rw [(split_flatten head group).1, (split_flatten head group).2] at hx
  rw [← hx, Index.reshape_comp]
  exact Index.reshape_id _

abbrev Matrix (b h m n : Nat) (α : Type) := Fin b → Fin h → Fin m → Fin n → α

/-- Operand pair after duplicating the right-hand head axis. -/
def repeated (x : Matrix b (h * g) m d α) (y : Matrix b h d n β)
    (batch : Fin b) (q : Fin (h * g)) (row : Fin m) (col : Fin n) (k : Fin d) :=
  (x batch q row k, y batch (outer q) k col)

/-- Pull back the flattened result position through the output reshape.
    The left input joined the same two axes. The right input is compact. -/
def grouped (layout : Route) (x : Matrix b (h * g) m d α) (y : Matrix b h d n β)
    (batch : Fin b) (q : Fin (h * g)) (row : Fin m) (col : Fin n) (k : Fin d) :=
  let (head, group) := layout.split q
  (x batch (layout.join head group) row k, y batch head k col)

namespace Ranked
open Index

def geometry (b h g m n d : Nat) : Dot.Geometry := ⟨[b, h], [g, m], [n], [d]⟩

/-- Axis 2 of the RHS is contracting. Put it last in Dot's canonical order. -/
def rhs (y : Matrix b h d n β) : Tensor [b, h, n, d] β := fun i =>
  y (head i) (head (tail i)) (head (tail (tail (tail i)))) (head (tail (tail i)))

def lhs (layout : Route) (x : Matrix b (h * g) m d α) : Tensor [b, h, g, m, d] α := fun i =>
  x (head i) (layout.join (head (tail i)) (head (tail (tail i))))
    (head (tail (tail (tail i)))) (head (tail (tail (tail (tail i)))))

theorem argument (layout : Route) (x : Matrix b (h * g) m d α) (y : Matrix b h d n β)
    (batch : Fin b) (q : Fin (h * g)) (row : Fin m) (col : Fin n) (k : Fin d) :
    let p : Dot.Program [b, h, g, m, d] [b, h, n, d] (geometry b h g m n d) :=
      ⟨.done _, .done _⟩
    let ij := cons batch (cons (layout.split q).1 scalar)
    let free := cons (layout.split q).2 (cons row scalar)
    Dot.argument p (lhs layout x) (rhs y) ((ij.join free).join (cons col scalar))
      (cons k scalar) = grouped layout x y batch q row col k := by
  intro p ij free
  exact Dot.argument_at p (lhs layout x) (rhs y) ij free (cons col scalar) (cons k scalar)

end Ranked

structure DotRequest where
  batch : Nat
  heads : Nat
  groups : Nat
  rows : Nat
  depth : Nat
  cols : Nat
  layout : Route

namespace DotRequest

def Formed (r : DotRequest) : Prop :=
  0 < r.batch ∧ 0 < r.heads ∧ 0 < r.groups ∧
  0 < r.rows ∧ 0 < r.depth ∧ 0 < r.cols

instance (r : DotRequest) : Decidable r.Formed := by unfold Formed; infer_instance

abbrev Query (r : DotRequest) (α : Type) :=
  Matrix r.batch (r.heads * r.groups) r.rows r.depth α

abbrev Shared (r : DotRequest) (β : Type) := Matrix r.batch r.heads r.depth r.cols β

def SameInputs (r : DotRequest) : Prop :=
  r.Formed ∧ ∀ (α β : Type) (x : r.Query α) (y : r.Shared β),
    repeated x y = grouped r.layout x y

theorem same_inputs (r : DotRequest)
    (ok : r.Formed ∧ r.layout.Compatible r.heads r.groups) : r.SameInputs := by
  refine ⟨ok.1, ?_⟩
  intro α β x y
  funext batch q row col k
  simp only [repeated, grouped, Route.join_split]
  rw [Route.head_eq _ ok.2]

/-- A single evaluator applied to the same ordered pairs has the same result.
    Mixing different accumulation schedules requires a separate argument. -/
theorem SameInputs.evaluate {r : DotRequest} (ok : r.SameInputs)
    (x : r.Query α) (y : r.Shared β) (batch : Fin r.batch)
    (q : Fin (r.heads * r.groups)) (row : Fin r.rows) (col : Fin r.cols)
    (eval : (Fin r.depth → α × β) → γ) :
    eval (repeated x y batch q row col) = eval (grouped r.layout x y batch q row col) := by
  rw [ok.2 α β x y]

def Mismatch (r : DotRequest) : Prop :=
  ∃ (x : r.Query Bool) (y : r.Shared Bool) (batch : Fin r.batch)
    (q : Fin (r.heads * r.groups)) (row : Fin r.rows) (col : Fin r.cols) (k : Fin r.depth),
    q.val = 1 ∧ repeated x y batch q row col k = (true, true) ∧
      grouped r.layout x y batch q row col k = (true, false)

theorem mismatch (r : DotRequest)
    (bad : r.Formed ∧ ¬r.layout.Compatible r.heads r.groups) : r.Mismatch := by
  obtain ⟨⟨hb, hh, hg, hm, hd, hn⟩, bad⟩ := bad
  unfold Route.Compatible at bad
  have wrong : r.layout = .tiled := by
    cases h : r.layout with
    | grouped => exact False.elim (bad (.inl h))
    | tiled => rfl
  have a : 1 < r.heads := by omega
  have b : 1 < r.groups := by omega
  let x : r.Query Bool := fun batch q i k =>
    decide (batch.val = 0 ∧ q.val = 1 ∧ i.val = 0 ∧ k.val = 0)
  let y : r.Shared Bool := fun batch head k j =>
    decide (batch.val = 0 ∧ head.val = 0 ∧ k.val = 0 ∧ j.val = 0)
  let q : Fin (r.heads * r.groups) := ⟨1, Route.one_lt a b⟩
  have he : (outer q).val = 0 := (Route.wrong_at_one a b).1
  have ht : ((Route.tiled.split q).1).val = 1 := (Route.wrong_at_one a b).2
  refine ⟨x, y, ⟨0, hb⟩, q, ⟨0, hm⟩, ⟨0, hn⟩, ⟨0, hd⟩, rfl, ?_⟩
  simp only [wrong, repeated, grouped, Route.join_split]
  have hq : q.val = 1 := rfl
  simp [x, y, he, ht, hq]

theorem Mismatch.refutes {r : DotRequest} (bad : r.Mismatch) : ¬r.SameInputs := by
  obtain ⟨x, y, b, q, i, j, k, _, src, dst⟩ := bad
  intro ok
  rw [ok.2 _ _ x y, dst] at src
  contradiction

theorem same_iff (r : DotRequest) :
    r.SameInputs ↔ r.Formed ∧ r.layout.Compatible r.heads r.groups := by
  refine ⟨fun ok => ⟨ok.1, ?_⟩, r.same_inputs⟩
  exact Classical.byContradiction fun bad => (r.mismatch ⟨ok.1, bad⟩).refutes ok

end DotRequest
end StableHLO.GQA
