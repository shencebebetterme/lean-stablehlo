import StableHLO.ReductionKinds

/-!
# A certificate for the shard merge emitted by the MLIR pass

The target records the exact binary tree of pointwise operations. Its leaves
are the argument numbers of the independent reductions. Validity checks
their count and order as well as the shapes, axes, identity and sum bound.
-/

namespace StableHLO.Reduction
variable {α : Type}

inductive Plan where
  | arg (index : Nat)
  | merge (left right : Plan)
  deriving Repr

namespace Plan

def order : Plan → List Nat
  | .arg i => [i]
  | .merge a b => a.order ++ b.order

/-- An invalid lookup has a total fallback. The order check makes it unreachable. -/
def assemble (parts : List (Schedule α)) : Plan → Schedule (Schedule α)
  | .arg i => .value (parts[i]?.getD .seed)
  | .merge a b => .branch (a.assemble parts) (b.assemble parts)

theorem inputs (p : Plan) (parts : List (Schedule α)) :
    (p.assemble parts).inputs = p.order.map fun i => parts[i]?.getD .seed := by
  induction p <;> simp_all [order, assemble, Schedule.inputs]

theorem uses_once (p : Plan) (parts : List (Schedule α))
    (ok : p.order = List.range parts.length) : (p.assemble parts).inputs = parts := by
  rw [inputs, ok]
  apply List.ext_getElem (by simp)
  intro i _ hi
  simp only [List.getElem_map, List.getElem_range, List.getElem?_eq_getElem hi, Option.getD_some]

end Plan

structure Request where
  kind : Kind
  rows : List Nat
  inputs : List Shape
  joined : Shape
  output : Shape
  axis : Nat
  dimensions : List Nat
  initial : Int
  target : Plan

namespace Request

def Valid (r : Request) : Prop :=
  2 ≤ r.rows.length ∧
  r.inputs = r.rows.map (· :: r.output) ∧ r.joined = r.rows.sum :: r.output ∧
  r.axis = 0 ∧ r.dimensions = [0] ∧ r.initial = r.kind.initial ∧
  r.target.order = List.range r.rows.length ∧
  (r.kind = .sumI8 → r.rows.sum ≤ 16777216)

instance (r : Request) : Decidable r.Valid := by unfold Valid; infer_instance

/-- A valid source schedule and a valid reduction schedule for every shard.
    Both can insert any number of copies of their unit, even on empty shards. -/
def Schedules (r : Request) (xs : List (Shard r.output r.kind.Input)) (j : Index r.output)
    (src : Schedule r.kind.Acc) (partials : List (Schedule r.kind.Acc)) : Prop :=
  src.inputs = ((Shard.concatenate xs).column j).map r.kind.convert ∧
  partials.map Schedule.inputs = xs.map fun x => (x.column j).map r.kind.convert

theorem schedules_exist (r : Request) (xs : List (Shard r.output r.kind.Input))
    (j : Index r.output) : ∃ src partials, r.Schedules xs j src partials := by
  refine ⟨.ordered (((Shard.concatenate xs).column j).map r.kind.convert),
          xs.map (fun x => .ordered ((x.column j).map r.kind.convert)), ?_⟩
  simp [Schedules, List.map_map, Function.comp_def]

/-- The two machine evaluations agree and every intermediate in either tree
    is exact. Quantification includes all legal reduction schedules. -/
def Correct (r : Request) : Prop :=
  r.Valid ∧ ∀ (xs : List (Shard r.output r.kind.Input)), xs.map Shard.rows = r.rows →
    ∀ (j : Index r.output) (src : Schedule r.kind.Acc)
      (partials : List (Schedule r.kind.Acc)), r.Schedules xs j src partials →
    let dst := r.target.assemble partials
    let eval := Schedule.machine r.kind.reducer r.kind.store
    src.Exact r.kind.reducer r.kind.store ∧
    dst.splice.Exact r.kind.reducer r.kind.store ∧
    eval src = eval (dst.map eval) ∧
    eval src = r.kind.reducer.reduce r.kind.convert (Shard.concatenate xs) j

theorem correct (r : Request) (h : r.Valid) : r.Correct := by
  refine ⟨h, ?_⟩
  intro xs sizes j src partials hs
  obtain ⟨_, _, _, _, _, _, order, bound⟩ := h
  obtain ⟨whole, pieces⟩ := hs
  have count : partials.length = r.rows.length := by
    have hh := congrArg List.length pieces
    simpa only [List.length_map, ← sizes] using hh
  rw [← count] at order
  let dst := r.target.assemble partials
  have parts : dst.inputs.map Schedule.inputs =
      xs.map (fun x => (x.column j).map r.kind.convert) := by
    rw [show dst.inputs = partials from Plan.uses_once _ _ order, pieces]
  have ⟨same, value⟩ := Schedule.split r.kind.reducer r.kind.convert xs j src dst whole parts
  have cap : r.kind = .sumI8 → ((Shard.concatenate xs).column j).length ≤ 16777216 := by
    rw [Shard.length_column, Shard.concatenate_rows, sizes]
    exact bound
  have left := r.kind.exact _ src whole cap
  have right := r.kind.exact _ dst.splice (same.symm.trans whole) cap
  refine ⟨left, right, ?_, ?_⟩
  · change src.machine _ _ = (dst.map (Schedule.machine _ _)).machine _ _
    rw [← Schedule.machine_splice, Schedule.machine_eq _ _ src left,
        Schedule.machine_eq _ _ dst.splice right, Schedule.eval_splice]
    exact value
  · change src.machine _ _ = _
    rw [Schedule.machine_eq _ _ src left, Schedule.eval_eq, whole]
    rfl

end Request
end StableHLO.Reduction
