import StableHLO.Convolution

/-!
Read a static convolution surrounded by layout operations. A dimension
list names the physical axes for the canonical coordinates, in this order:
[N,H,W,C] for the input, [KH,KW,C,F] for the kernel, [N,OH,OW,F] for
the result. The result permutation must run in the opposite direction.
-/

namespace StableHLO.Conv

structure Operation where
  geometry : Geometry
  inputOps : List Op
  filterOps : List Op
  inputDims : List Nat
  filterDims : List Nat
  outputDims : List Nat
  result : Shape
  outputOps : List Op

def Operation.lower (op : Operation) (s t u : Shape) :
    Except String (Program s t u op.geometry) := do
  let ⟨a, lhs⟩ ← Op.lowerPath s op.inputOps
  let ⟨b, rhs⟩ ← Op.lowerPath t op.filterOps
  let ⟨c, target⟩ ← Op.lowerPath op.result op.outputOps
  let p ← Op.readPermutation a op.geometry.input op.inputDims
  let q ← Op.readPermutation b op.geometry.filter op.filterDims
  let r ← Op.readPermutation op.result op.geometry.output op.outputDims
  if h : c = u then
    return ⟨lhs.snoc (.axes p.asBroadcast), rhs.snoc (.axes q.asBroadcast),
      .cons (.axes r.reverse.asBroadcast) (h ▸ target)⟩
  else throw "convolution output shape does not match function result"

structure Request where
  input : Shape
  filter : Shape
  output : Shape
  before : Operation
  after : Operation

namespace Request

abbrev Side (r : Request) := Program r.input r.filter r.output r.before.geometry

def lower (r : Request) : Except String (r.Side × r.Side) := do
  unless r.before.geometry.valid do throw "invalid convolution geometry"
  let p ← r.before.lower r.input r.filter r.output
  let q ← r.after.lower r.input r.filter r.output
  if h : r.after.geometry = r.before.geometry then
    return (p, cast (congrArg (Program r.input r.filter r.output) h) q)
  else throw "different convolution geometries"

def accepts (r : Request) (terms : Nat) : Bool :=
  match r.lower with
  | .error _ => false
  | .ok (p, q) =>
    r.before.geometry.valid && decide (r.after.geometry = r.before.geometry) &&
    decide (r.before.geometry.terms = terms) && same p q

/-- Check both the claimed scale and the equality of all canonical input
pairs, as well as equality of the physical outputs with any common evaluator.
An accepted certificate also witnesses successful shape and permutation checks. -/
def Preserves (r : Request) (terms : Nat) : Prop :=
  r.before.geometry.valid = true ∧
  r.after.geometry = r.before.geometry ∧
  r.before.geometry.terms = terms ∧
  ∃ p q : r.Side, r.lower = .ok (p, q) ∧
    ∀ (α β : Type) (padding : α) (x : Tensor r.input α) (f : Tensor r.filter β),
      argument p padding x f = argument q padding x f ∧
      ∀ (γ : Type) (reduce : Evaluator r.before.geometry α β γ),
        evaluate p reduce padding x f = evaluate q reduce padding x f

theorem preserves_of_accepts (r : Request) (n : Nat) (h : r.accepts n = true) :
    r.Preserves n := by
  unfold accepts at h
  split at h
  · contradiction
  · next p q accepted =>
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    obtain ⟨⟨⟨valid, e⟩, count⟩, same⟩ := h
    exact ⟨valid, e, count, p, q, accepted, fun _ _ => same_sound p q same⟩

end Request
end StableHLO.Conv
