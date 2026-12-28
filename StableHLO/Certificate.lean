import StableHLO.Import

/-!
# Replayable statements for individual rewrites

These schemas start at unchecked shape and operator attributes. A positive
certificate states that lowering succeeded and every tensor is preserved.
A negative one binds the actual coordinates to a distinguishing Boolean input.
The decision procedure can be re-evaluated by the Lean kernel.
-/
namespace StableHLO

structure Request where
  input : Shape
  before : List Op
  after : List Op

namespace Request

inductive Result where
  | equivalent
  | different (output beforeInput afterInput : List Nat)
  | unknown
  | invalid
  deriving DecidableEq

def lower (r : Request) : Except String (Pair r.input) :=
  lowerPair r.input r.before r.after

def result (r : Request) (limit : Nat) : Result :=
  match r.lower with
  | .error _ => .invalid
  | .ok pair =>
    match pair.before.check pair.after limit with
    | .equivalent _ => .equivalent
    | .different _ j =>
      .different j.coords (pair.before.pull j).coords (pair.after.pull j).coords
    | .unknown => .unknown

def Equivalent (r : Request) : Prop :=
  ∃ pair : Pair r.input, r.lower = .ok pair ∧
    ∀ (α : Type) (x : Tensor r.input α), pair.before.run x = pair.after.run x

def Different (r : Request) (out lhs rhs : List Nat) : Prop :=
  ∃ pair : Pair r.input, r.lower = .ok pair ∧ ∃ j : Index pair.output,
    j.coords = out ∧ (pair.before.pull j).coords = lhs ∧ (pair.after.pull j).coords = rhs ∧
    pair.before.run (Path.pulse (pair.before.pull j)) j = true ∧
    pair.after.run (Path.pulse (pair.before.pull j)) j = false

theorem equivalent_of_result (r : Request) (limit : Nat)
    (h : r.result limit = .equivalent) : r.Equivalent := by
  unfold result at h
  split at h
  · contradiction
  · next pair hp =>
    split at h
    · next m hm => exact ⟨pair, hp, fun _ x => pair.before.check_equivalent pair.after limit m hm x⟩
    · contradiction
    · contradiction

theorem different_of_result (r : Request) (limit : Nat) (out lhs rhs : List Nat)
    (h : r.result limit = .different out lhs rhs) : r.Different out lhs rhs := by
  unfold result at h
  split at h
  · contradiction
  · next pair hp =>
    split at h
    · contradiction
    · next m j hm =>
      cases h
      exact ⟨pair, hp, j, rfl, rfl, rfl, pair.before.check_different pair.after limit m j hm⟩
    · contradiction

end Request
end StableHLO
