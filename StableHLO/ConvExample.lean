import StableHLO.ConvImport

/-!
# A shape-correct failure in a two-channel pointwise convolution

NCHW and NHWC both have shape [1,2,2,2]. Erasing the input transpose
without updating the channel axis reads a different input. The example
uses a unit pulse and a filter whose first output selects channel one.
All numbers are small natural numbers.
-/

namespace StableHLO.Conv.Example

abbrev axis : Window := ⟨2, 1, 1, 1, 0, 0⟩
abbrev g : Geometry := ⟨1, 2, 2, axis, axis⟩
abbrev image : Shape := [1, 2, 2, 2]
abbrev kernel : Shape := [2, 2, 1, 1]

def original : Operation :=
  ⟨g, [.transpose image [0,2,3,1]], [.transpose [1,1,2,2] [2,3,1,0]],
   [0,1,2,3], [0,1,2,3], [0,1,2,3], image, [.transpose image [0,3,1,2]]⟩

def folded : Operation :=
  ⟨g, [], [], [0,2,3,1], [2,3,1,0], [0,2,3,1], image, []⟩

def wrong : Operation := {folded with inputDims := [0,1,2,3]}

def rewrite (op : Operation) : Request := ⟨image, kernel, image, original, op⟩

theorem accepted : (rewrite folded).Preserves 16 :=
  Request.preserves_of_accepts _ _ (by decide +kernel)

theorem refused : (rewrite wrong).accepts 16 = false := by decide +kernel

def point (c : Fin 2) : Index g.contract :=
  Index.cons 0 (Index.cons 0 (Index.cons c Index.scalar))

def dot : Evaluator g Nat Nat Nat := fun _ pair =>
  let mul := fun c => (pair (point c)).1 * (pair (point c)).2
  mul 0 + mul 1

def pulse (s : Shape) : Tensor s Nat :=
  fun i => if i.coords = [0,1,0,0] then 1 else 0

def origin : Index image :=
  Index.cons 0 (Index.cons 0 (Index.cons 0 (Index.cons 0 Index.scalar)))

def score (op : Operation) : Option Nat := do
  let p ← (op.lower image kernel image).toOption
  if h : op.geometry = g then
    let prog := cast (congrArg (Program image kernel image) h) p
    return evaluate prog dot 0 (pulse image) (pulse kernel) origin
  else none

/-- This distinguishes the actual computed output. Merely failing a
sufficient equivalence test would not imply different numerical results. -/
theorem counterexample :
    score original = some 1 ∧ score folded = some 1 ∧ score wrong = some 0 := by
  decide +kernel

end StableHLO.Conv.Example
