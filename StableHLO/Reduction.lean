import StableHLO.Index

/-!
# Leading-axis concatenate and reduce

Keep the trailing shape arbitrary. A column is the vector at one fixed
trailing index, including the unique empty tuple for a vector input.
A reduction schedule is a full binary tree with input leaves in lexicographic
order and an arbitrary number of interspersed copies of the initial value.
-/

namespace StableHLO.Reduction
variable {s : Shape} {α β : Type}

/-- One shard, with a dynamically chosen row count but a shared trailing shape. -/
structure Shard (s : Shape) (α : Type) where
  rows : Nat
  values : Tensor (rows :: s) α

namespace Shard

def empty (s : Shape) (α : Type) : Shard s α :=
  ⟨0, fun i => Fin.elim0 (Index.head i)⟩

def append (x y : Shard s α) : Shard s α where
  rows := x.rows + y.rows
  values j := if h : (Index.head j).val < x.rows then
      x.values (Index.cons ⟨_, h⟩ (Index.tail j))
    else
      y.values (Index.cons ⟨(Index.head j).val - x.rows, by
        have := (Index.head j).isLt
        omega⟩ (Index.tail j))

theorem append_left (x y : Shard s α) (i : Fin x.rows) (j : Index s) :
    (x.append y).values (Index.cons (i.castLE (Nat.le_add_right _ _)) j) =
      x.values (Index.cons i j) := by
  simp [append, i.isLt]

theorem append_right (x y : Shard s α) (i : Fin y.rows) (j : Index s) :
    (x.append y).values (Index.cons (i.natAdd x.rows) j) =
      y.values (Index.cons i j) := by
  simp [append]
  intro h
  omega

def column (x : Shard s α) (j : Index s) : List α :=
  List.ofFn fun i : Fin x.rows => x.values (Index.cons i j)

@[simp] theorem length_column (x : Shard s α) (j : Index s) :
    (x.column j).length = x.rows := List.length_ofFn

theorem column_append (x y : Shard s α) (j : Index s) :
    (x.append y).column j = x.column j ++ y.column j := by
  change (List.ofFn fun i : Fin (x.rows + y.rows) =>
    (x.append y).values (Index.cons i j)) = _
  rw [List.ofFn_add (n := x.rows) (m := y.rows)]
  exact congr (congrArg List.append (congrArg List.ofFn (funext fun i => append_left x y i j)))
    (congrArg List.ofFn (funext fun i => append_right x y i j))

def concatenate : List (Shard s α) → Shard s α
  | [] => empty s α
  | x :: xs => x.append (concatenate xs)

theorem concatenate_rows (xs : List (Shard s α)) :
    (concatenate xs).rows = (xs.map rows).sum := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    change x.rows + (concatenate xs).rows = _
    simp [ih]

theorem column_concatenate (xs : List (Shard s α)) (j : Index s) :
    (concatenate xs).column j = (xs.map (·.column j)).flatten := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [concatenate, column_append, ih]

end Shard

/-- A monoid with its laws explicit. No reordering assumption is built in. -/
structure Reducer (α : Type) where
  op : α → α → α
  init : α
  assoc : ∀ x y z, op (op x y) z = op x (op y z)
  left : ∀ x, op init x = x
  right : ∀ x, op x init = x

namespace Reducer

def fold (r : Reducer α) (xs : List α) : α := xs.foldr r.op r.init

theorem fold_append (r : Reducer α) (xs ys : List α) :
    r.fold (xs ++ ys) = r.op (r.fold xs) (r.fold ys) := by
  induction xs with
  | nil => exact (r.left _).symm
  | cons x xs ih =>
    change r.op x (r.fold (xs ++ ys)) = r.op (r.op x (r.fold xs)) (r.fold ys)
    rw [ih, r.assoc]

theorem fold_flatten (r : Reducer α) (xs : List (List α)) :
    r.fold xs.flatten = r.fold (xs.map r.fold) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    rw [List.flatten_cons, fold_append, ih]
    rfl

/-- A canonical evaluation for the single reduced dimension [0]. -/
def reduce (r : Reducer α) (convert : β → α) (x : Shard s β) : Tensor s α :=
  fun j => r.fold ((x.column j).map convert)

/-- Concatenate, optionally widen each element, then reduce. The equivalent
    expression on the right uses only one reduced value from each shard. -/
theorem split (r : Reducer α) (convert : β → α) (xs : List (Shard s β)) (j : Index s) :
    r.reduce convert (Shard.concatenate xs) j =
      r.fold (xs.map fun x => r.reduce convert x j) := by
  simp only [reduce, Shard.column_concatenate, List.map_flatten, fold_flatten,
    List.map_map, Function.comp_def]

/-- If a separate optimization also permutes shards, commutativity suffices. -/
theorem reordered (r : Reducer α) (comm : ∀ x y, r.op x y = r.op y x)
    (convert : β → α) (xs ys : List (Shard s β)) (h : xs.Perm ys) (j : Index s) :
    r.reduce convert (Shard.concatenate xs) j =
      r.fold (ys.map fun y => r.reduce convert y j) := by
  rw [split]
  apply (h.map _).foldr_eq'
  intro x _ y _ z
  rw [← r.assoc, comm y x, r.assoc]

end Reducer

inductive Schedule (α : Type) where
  | value (x : α)
  | seed
  | branch (left right : Schedule α)

namespace Schedule

/-- Erase only initial-value leaves. A data value equal to the initial value
    is still a distinct input leaf. -/
def inputs : Schedule α → List α
  | .value x => [x]
  | .seed => []
  | .branch l r => l.inputs ++ r.inputs

def eval (a : Reducer α) : Schedule α → α
  | .value x => x
  | .seed => a.init
  | .branch l r => a.op (l.eval a) (r.eval a)

def ordered : List α → Schedule α
  | [] => .seed
  | x :: xs => .branch (.value x) (ordered xs)

@[simp] theorem inputs_ordered (xs : List α) : (ordered xs).inputs = xs := by
  induction xs <;> simp_all [ordered, inputs]

/-- Every legal parenthesization and placement of units gives the same answer. -/
theorem eval_eq (a : Reducer α) (t : Schedule α) : t.eval a = a.fold t.inputs := by
  induction t with
  | value x => exact (a.right x).symm
  | seed => rfl
  | branch l r ihl ihr => rw [eval, inputs, a.fold_append, ihl, ihr]

def map (f : α → β) : Schedule α → Schedule β
  | .value x => .value (f x)
  | .seed => .seed
  | .branch l r => .branch (l.map f) (r.map f)

/-- Substitute the individual shard schedules into a tree of partial results. -/
def splice : Schedule (Schedule α) → Schedule α
  | .value t => t
  | .seed => .seed
  | .branch l r => .branch l.splice r.splice

theorem inputs_splice (t : Schedule (Schedule α)) :
    t.splice.inputs = (t.inputs.map inputs).flatten := by
  induction t <;> simp_all [splice, inputs]

theorem eval_splice (a : Reducer α) (t : Schedule (Schedule α)) :
    t.splice.eval a = (t.map (eval a)).eval a := by
  induction t <;> simp_all [splice, eval, map]

/-- Source, local reductions and final merge can choose different trees. -/
theorem split (a : Reducer α) (convert : β → α) (xs : List (Shard s β)) (j : Index s)
    (before : Schedule α) (after : Schedule (Schedule α))
    (whole : before.inputs = ((Shard.concatenate xs).column j).map convert)
    (parts : after.inputs.map inputs = xs.map fun x => (x.column j).map convert) :
    before.inputs = after.splice.inputs ∧
      before.eval a = (after.map (eval a)).eval a := by
  have he : before.inputs = after.splice.inputs := by
    rw [whole, inputs_splice, parts, Shard.column_concatenate, List.map_flatten]
    simp only [List.map_map, Function.comp_def]
  refine ⟨he, ?_⟩
  rw [← eval_splice, eval_eq, eval_eq, he]

end Schedule

end StableHLO.Reduction
