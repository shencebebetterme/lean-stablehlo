import StableHLO.Check

/-!
# From unchecked operator attributes to a typed path

Every successful conversion constructs the corresponding shape, axis and
inverse witnesses. Invalid attributes are rejected before normalization.
-/
namespace StableHLO
variable {s t : Shape}

/-- Unchecked attributes from one static StableHLO instruction. -/
inductive Op where
  | reshape (shape : Shape)
  | transpose (shape : Shape) (permutation : List Nat)
  | broadcastInDim (shape : Shape) (broadcastDimensions : List Nat)
  deriving Repr

namespace Op

def output : Op → Shape
  | .reshape t | .transpose t _ | .broadcastInDim t _ => t

/-- First check the input vector length, then bound every axis. -/
def readAxes (s t : Shape) (values : List Nat) (label : String) :
    Except String (Axis s → Axis t) := do
  if h : values.length = s.length then
    let f := fun i : Axis s => values.get (i.cast h.symm)
    if hb : ∀ i, f i < t.length then
      return fun i => ⟨f i, hb i⟩
    else throw s!"{label} contains an axis outside [0, {t.length})"
  else throw s!"{label} needs {s.length} entries, got {values.length}"

def readBroadcast (s t : Shape) (dims : List Nat) : Except String (Broadcast s t) := do
  let f ← readAxes s t dims "broadcast_dimensions"
  if hu : ∀ i j, f i = f j → i = j then
    if hd : ∀ i, s.get i = 1 ∨ s.get i = t.get (f i) then
      return ⟨f, hu, hd⟩
    else throw s!"incompatible broadcast from {s} to {t} along {dims}"
  else throw "broadcast_dimensions must be unique"

def readPermutation (s t : Shape) (dims : List Nat) : Except String (Permutation s t) := do
  if hr : s.length = t.length then
    let f ← readAxes t s dims "permutation"
    -- The fallback is unobservable on success. Both inverse laws are checked.
    let g := fun i : Axis s =>
      ((List.finRange t.length).find? (fun j => f j == i)).getD (i.cast hr)
    if hi : (∀ i, f (g i) = i) ∧ (∀ j, g (f j) = j) then
      if hd : ∀ j, t.get j = s.get (f j) then
        return ⟨f, g, hi.1, hi.2, hd⟩
      else throw s!"transpose of {s} by {dims} does not have shape {t}"
    else throw "permutation must contain every input axis exactly once"
  else throw "transpose requires equal input and output ranks"

def lower (s : Shape) : (op : Op) → Except String (Step s op.output)
  | .reshape t =>
    if h : s.prod = t.prod then .ok (.reshape h)
    else .error s!"reshape changes element count from {s.prod} to {t.prod}"
  | .transpose t dims => do return .axes (← readPermutation s t dims).asBroadcast
  | .broadcastInDim t dims => do return .axes (← readBroadcast s t dims)

def lowerPath (s : Shape) (ops : List Op) (k : Nat := 0) : Except String (Σ t, Path s t) :=
  match ops with
  | [] => .ok ⟨s, .done s⟩
  | op :: tail => do
    let a ← (op.lower s).mapError fun msg => s!"op[{k}] {msg}"
    let ⟨t, p⟩ ← lowerPath op.output tail (k + 1)
    return ⟨t, .cons a p⟩

end Op

/-- Two paths with the same input and output shapes, ready for validation. -/
structure Pair (s : Shape) where
  output : Shape
  before : Path s output
  after : Path s output

def lowerPair (input : Shape) (before after : List Op) : Except String (Pair input) := do
  let ⟨s, p⟩ ← (Op.lowerPath input before).mapError fun e => "before " ++ e
  let ⟨t, q⟩ ← (Op.lowerPath input after).mapError fun e => "after " ++ e
  if h : t = s then return ⟨s, p, h ▸ q⟩
  else throw s!"output shapes differ, before {s}, after {t}"

end StableHLO
