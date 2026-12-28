import StableHLO.Dot
import StableHLO.Import

/-!
# From dot_general dimension numbers to canonical operand paths

The free dimensions are all remaining axes in increasing order. In contrast,
batching and contracting dimensions retain the order supplied by the operation.
The canonical transpose is checked as a full permutation. This rejects repeated
axes and intersections between batching and contracting dimensions.
-/
namespace StableHLO
variable {s t u : Shape}

def Path.snoc {s t : Shape} (p : Path s t) (a : Step t u) : Path s u :=
  match p with
  | .done _ => .cons a (.done _)
  | .cons b q => .cons b (q.snoc a)

theorem Path.snoc_pull (p : Path s t) (a : Step t u) (j : Index u) :
    (p.snoc a).pull j = p.pull (a.pull j) := by
  induction p with
  | done => rfl
  | cons b p ih => exact congrArg b.pull (ih a)

namespace Dot

structure Feed where
  ops : List Op
  batching : List Nat
  contracting : List Nat

structure Canonical (s : Shape) where
  batch : Shape
  free : Shape
  contracting : Shape
  path : Path s ((batch ++ free) ++ contracting)

def selectDims (shape : Shape) (axes : List Nat) : Except String Shape :=
  axes.mapM fun d =>
    match shape[d]? with
    | some n => .ok n
    | none => .error s!"dot axis {d} outside rank {shape.length}"

def Feed.lower (f : Feed) (s : Shape) : Except String (Canonical s) := do
  let ⟨t, explicitPath⟩ ← Op.lowerPath s f.ops
  let free := (List.range t.length).filter fun i =>
    !(f.batching.contains i || f.contracting.contains i)
  let b ← selectDims t f.batching
  let a ← selectDims t free
  let k ← selectDims t f.contracting
  let order := (f.batching ++ free) ++ f.contracting
  let perm ← Op.readPermutation t ((b ++ a) ++ k) order
  return ⟨b, a, k, explicitPath.snoc (.axes perm.asBroadcast)⟩

structure Operation where
  lhs : Feed
  rhs : Feed
  output : Shape

def Operation.lower (op : Operation) (s t : Shape) :
    Except String (Σ g, Program s t g) := do
  let l ← (op.lhs.lower s).mapError ("lhs " ++ ·)
  let r ← (op.rhs.lower t).mapError ("rhs " ++ ·)
  if hb : r.batch = l.batch then
    if hk : r.contracting = l.contracting then
      let g : Geometry := ⟨l.batch, l.free, r.free, l.contracting⟩
      unless g.output = op.output do
        throw s!"dot output {op.output} does not match inferred {g.output}"
      have h : (r.batch ++ r.free) ++ r.contracting = g.rhs := by
        rw [hb, hk]
        rfl
      return ⟨g, l.path, h ▸ r.path⟩
    else throw "contracting dimensions disagree"
  else throw "batching dimensions disagree"

structure Request where
  lhsInput : Shape
  rhsInput : Shape
  before : Operation
  after : Operation

structure Pair (s t : Shape) where
  geometry : Geometry
  before : Program s t geometry
  after : Program s t geometry

def Request.lower (r : Request) : Except String (Pair r.lhsInput r.rhsInput) := do
  let ⟨g, p⟩ ← (r.before.lower r.lhsInput r.rhsInput).mapError ("before " ++ ·)
  let ⟨g', q⟩ ← (r.after.lower r.lhsInput r.rhsInput).mapError ("after " ++ ·)
  if h : g' = g then return ⟨g, p, h ▸ q⟩
  else throw "expected the same batch, free and ordered contracting shapes"

inductive Side where
  | lhs
  | rhs
  deriving DecidableEq

inductive Result where
  | same
  | mismatch (side : Side) (canonical beforeInput afterInput : List Nat)
  | unknown
  | invalid
  deriving DecidableEq

def Pair.compare (p : Pair s t) (limit : Nat) : Result :=
  match p.before.lhs.check p.after.lhs limit, p.before.rhs.check p.after.rhs limit with
  | .different _ j, _ => .mismatch .lhs j.coords
      (p.before.lhs.pull j).coords (p.after.lhs.pull j).coords
  | _, .different _ j => .mismatch .rhs j.coords
      (p.before.rhs.pull j).coords (p.after.rhs.pull j).coords
  | .equivalent _, .equivalent _ => .same
  | _, _ => .unknown

def Request.result (r : Request) (limit : Nat) : Result :=
  match r.lower with
  | .error _ => .invalid
  | .ok pair => pair.compare limit

/-- Every ordered operand pair agrees, and hence so does every common
evaluation policy, including any fixed reduction schedule. -/
def Request.SameInputs (r : Request) : Prop :=
  ∃ pair : Pair r.lhsInput r.rhsInput, r.lower = .ok pair ∧
    ∀ (α β : Type) (x : Tensor r.lhsInput α) (y : Tensor r.rhsInput β),
      argument pair.before x y = argument pair.after x y ∧
      ∀ (γ : Type) (reduce : Evaluator pair.geometry α β γ),
        evaluate pair.before reduce x y = evaluate pair.after reduce x y

theorem Request.same_of_result (r : Request) (limit : Nat)
    (h : r.result limit = .same) : r.SameInputs := by
  unfold result at h
  split at h
  · contradiction
  · next pair hp =>
    refine ⟨pair, hp, ?_⟩
    intro α β x y
    unfold Pair.compare at h
    split at h <;> try contradiction
    next ml mr hl hr =>
      have ha := check_argument pair.before pair.after limit ml mr hl hr x y
      exact ⟨ha, fun _ reduce => evaluate_congr _ _ reduce x y ha⟩

def operandMismatch (p q : Path s t) (out lhs rhs : List Nat) : Prop :=
  ∃ j : Index t, j.coords = out ∧ (p.pull j).coords = lhs ∧ (q.pull j).coords = rhs ∧
    p.run (Path.pulse (p.pull j)) j = true ∧ q.run (Path.pulse (p.pull j)) j = false

/-- A failed access check distinguishes the two canonical operands. This
is deliberately weaker than an assertion about the final numeric output. -/
def Request.Mismatch (r : Request) (side : Side) (out lhs rhs : List Nat) : Prop :=
  ∃ pair : Pair r.lhsInput r.rhsInput, r.lower = .ok pair ∧
    match side with
    | .lhs => operandMismatch pair.before.lhs pair.after.lhs out lhs rhs
    | .rhs => operandMismatch pair.before.rhs pair.after.rhs out lhs rhs

theorem Request.mismatch_of_result (r : Request) (limit : Nat) (side : Side)
    (out lhs rhs : List Nat) (h : r.result limit = .mismatch side out lhs rhs) :
    r.Mismatch side out lhs rhs := by
  unfold result at h
  split at h
  · contradiction
  · next pair hp =>
    refine ⟨pair, hp, ?_⟩
    unfold Pair.compare at h
    split at h
    · next _ m j _ =>
      cases h
      exact ⟨j, rfl, rfl, rfl, pair.before.lhs.check_different pair.after.lhs limit m j (by assumption)⟩
    · next m j _ _ =>
      cases h
      exact ⟨j, rfl, rfl, rfl, pair.before.rhs.check_different pair.after.rhs limit m j (by assumption)⟩
    · contradiction
    · contradiction

end Dot
end StableHLO
