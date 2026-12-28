import StableHLO.DotImport

/-!
# Static two-dimensional convolution

One feature group, one batch group, unit input dilation, nonnegative
padding, positive strides and kernel dilations, no window reversal.
An output sees a row-major [kernel height, kernel width, channel] family
of ordered pairs. Each missing input is replaced by the padding value.
The layout proof does not change that family or assume associativity.
-/

namespace StableHLO.Conv

/-- Geometry of a single spatial axis, in logical spatial order. -/
structure Window where
  input : Nat
  kernel : Nat
  stride : Nat
  dilation : Nat
  low : Nat
  high : Nat
  deriving DecidableEq

namespace Window

def padded (w : Window) := w.low + w.input + w.high

def span (w : Window) := (w.kernel - 1) * w.dilation + 1

/-- The guard is necessary because subtraction on naturals truncates. -/
def count (w : Window) : Nat :=
  if w.span ≤ w.padded then (w.padded - w.span) / w.stride + 1 else 0

def valid (w : Window) : Bool :=
  decide (0 < w.input ∧ 0 < w.kernel ∧ 0 < w.stride ∧ 0 < w.dilation ∧ 0 < w.count)

def position (w : Window) (o : Fin w.count) (k : Fin w.kernel) : Nat :=
  o.val * w.stride + k.val * w.dilation

theorem fits (w : Window) (h : w.valid = true) (o : Fin w.count) (k : Fin w.kernel) :
    w.position o k < w.padded := by
  obtain ⟨_, _, step, _, _⟩ := of_decide_eq_true h
  have ho := o.isLt
  unfold count at ho
  split at ho
  · have last : o.val ≤ (w.padded - w.span) / w.stride := by omega
    have start := (Nat.le_div_iff_mul_le step).mp last
    have tail := Nat.mul_le_mul_right w.dilation (show k.val ≤ w.kernel - 1 by omega)
    unfold position
    unfold span at *
    omega
  · omega

/-- Return no input coordinate precisely on either padded edge. -/
def source (w : Window) (o : Fin w.count) (k : Fin w.kernel) : Option (Fin w.input) :=
  let p := w.position o k
  if h : w.low ≤ p ∧ p < w.low + w.input then some ⟨p - w.low, by omega⟩ else none

theorem source_some (w : Window) (o : Fin w.count) (k : Fin w.kernel) (i : Fin w.input) :
    w.source o k = some i ↔ w.position o k = w.low + i.val := by
  unfold source
  dsimp only
  split <;> simp [Fin.ext_iff] <;> omega

theorem source_none (w : Window) (o : Fin w.count) (k : Fin w.kernel) :
    w.source o k = none ↔ w.position o k < w.low ∨ w.low + w.input ≤ w.position o k := by
  unfold source
  dsimp only
  split <;> simp <;> omega

end Window

structure Geometry where
  batch : Nat
  channels : Nat
  features : Nat
  h : Window
  w : Window
  deriving DecidableEq

def Geometry.valid (g : Geometry) : Bool :=
  g.h.valid && g.w.valid && decide (0 < g.batch ∧ 0 < g.channels ∧ 0 < g.features)

abbrev Geometry.input (g : Geometry) : Shape := [g.batch, g.h.input, g.w.input, g.channels]
abbrev Geometry.filter (g : Geometry) : Shape := [g.h.kernel, g.w.kernel, g.channels, g.features]
abbrev Geometry.output (g : Geometry) : Shape := [g.batch, g.h.count, g.w.count, g.features]
abbrev Geometry.contract (g : Geometry) : Shape := [g.h.kernel, g.w.kernel, g.channels]

/-- Includes padded zero slots. This is a logical size, not a hardware operation count. -/
def Geometry.terms (g : Geometry) := g.output.prod * g.contract.prod

variable {s t u : Shape} {g : Geometry} {α β γ : Type}

/-- Three checked paths map physical coordinates to and from canonical coordinates. -/
structure Program (s t u : Shape) (g : Geometry) where
  input : Path s g.input
  filter : Path t g.filter
  output : Path g.output u

def inputIndex (g : Geometry) (o : Index g.output) (k : Index g.contract) :
    Option (Index g.input) := do
  let i ← g.h.source (o 1) (k 0)
  let j ← g.w.source (o 2) (k 1)
  return Index.cons (o 0) (Index.cons i (Index.cons j (Index.cons (k 2) Index.scalar)))

def filterIndex (g : Geometry) (o : Index g.output) (k : Index g.contract) : Index g.filter :=
  Index.cons (k 0) (Index.cons (k 1) (Index.cons (k 2) (Index.cons (o 3) Index.scalar)))

/-- Canonical output coordinate followed by kernel height, width and input channel. -/
def argument (p : Program s t u g) (padding : α) (x : Tensor s α) (f : Tensor t β)
    (o : Index g.output) (k : Index g.contract) : α × β :=
  ((inputIndex g o k).elim padding (p.input.run x), p.filter.run f (filterIndex g o k))

/-- Use the same evaluation order and arithmetic on both paths. -/
abbrev Evaluator (g : Geometry) (α β γ : Type) :=
  Index g.output → (Index g.contract → α × β) → γ

def evaluate (p : Program s t u g) (reduce : Evaluator g α β γ) (padding : α)
    (x : Tensor s α) (f : Tensor t β) : Tensor u γ :=
  p.output.run fun o => reduce o (argument p padding x f o)

def agrees (p q : Path s t) : Bool :=
  match p.check q 0 with
  | .equivalent _ => true
  | _ => false

theorem run_eq (p q : Path s t) (h : agrees p q = true) (x : Tensor s α) :
    p.run x = q.run x := by
  unfold agrees at h
  split at h <;> try contradiction
  next m ok => exact p.check_equivalent q 0 m ok x

def same (p q : Program s t u g) : Bool :=
  agrees p.input q.input && agrees p.filter q.filter && agrees p.output q.output

theorem same_sound (p q : Program s t u g) (h : same p q = true)
    (padding : α) (x : Tensor s α) (f : Tensor t β) :
    argument p padding x f = argument q padding x f ∧
      ∀ (γ : Type) (reduce : Evaluator g α β γ),
        evaluate p reduce padding x f = evaluate q reduce padding x f := by
  simp only [same, Bool.and_eq_true] at h
  obtain ⟨⟨ha, hb⟩, hc⟩ := h
  have args : argument p padding x f = argument q padding x f := by
    funext o k
    simp only [argument, run_eq _ _ ha x, run_eq _ _ hb f]
  refine ⟨args, ?_⟩
  intro γ reduce
  unfold evaluate
  rw [args, run_eq _ _ hc]

end StableHLO.Conv
