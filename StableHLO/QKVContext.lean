import StableHLO.QKV

/-!
# Reusing a projection kernel in a larger deterministic computation

The context can call the projection on new weights, activations and zero
points derived from earlier calls. It can include arbitrary numerical
operations, provided it denotes the same function on both sides.
-/

namespace StableHLO.QKV.Request
open Projection Reduction

abbrev Unsigned (r : Request) := Index r.frame → Fin r.depth → UInt8
abbrev Output (r : Request) := (p : Port) → Index r.frame → Fin (r.widths.get p) → Int
abbrev Kernel (r : Request) := r.Unsigned → UInt8 → r.Weights → r.Output

def reference (r : Request) : r.Kernel :=
  fun u z w p i j => affine (u i) z (w p j)

def corrected (z : UInt8) (t c : Schedule Int) : Int :=
  Sum.store32 (t.machine Sum.add Sum.store32 + Sum.store32
    ((128 - (z.toNat : Int)) * c.machine Sum.add Sum.store32))

/-- A candidate may pick different reduction schedules for each call and
    output element. The only cross-channel access is the checked slice. -/
def Realizes (r : Request) (f : r.Kernel) : Prop :=
  ∃ h : r.Formed, ∀ (u : r.Unsigned) (z : UInt8) (w : r.Weights)
    (p : Port) (i : Index r.frame) (j : Fin (r.widths.get p)), ∃ t c : Schedule Int,
    t.inputs.Perm (products (signed ∘ u i) (r.pack w (r.target h p j))) ∧
    c.inputs.Perm (List.ofFn fun k => (w p j k).toInt) ∧
    f u z w p i j = corrected z t c

/-- One realizable kernel, with both product and column schedules ordered. -/
def ordered (r : Request) (h : r.Formed) : r.Kernel := fun u z w p i j =>
  corrected z
    (.ordered (products (signed ∘ u i) (r.pack w (r.target h p j))))
    (.ordered (List.ofFn fun k => (w p j k).toInt))

theorem realizes_ordered (r : Request) (h : r.Formed) : r.Realizes (r.ordered h) := by
  refine ⟨h, ?_⟩
  intro u z w p i j
  exact ⟨.ordered _, .ordered _, by simp, by simp, rfl⟩

theorem CorrectAffine.kernel_eq {r : Request} (ok : r.CorrectAffine) {f : r.Kernel}
    (fits : r.Realizes f) : f = r.reference := by
  obtain ⟨h, exec⟩ := fits
  funext u z w p i j
  obtain ⟨t, c, ht, hc, value⟩ := exec u z w p i j
  exact value.trans (ok.2 h u z w i p j t c ht hc).2.2.2

/-- A pure context, e.g. a stack of encoder layers, cannot distinguish the
    replacement. Establishing that a runtime matches this model is external. -/
theorem CorrectAffine.in_context {r : Request} (ok : r.CorrectAffine)
    {β : Type} (context : r.Kernel → β) {f : r.Kernel} (fits : r.Realizes f) :
    context f = context r.reference :=
  congrArg context (ok.kernel_eq fits)

end StableHLO.QKV.Request
