import StableHLO.GQAInline
open StableHLO.GQA

namespace Region0
def rewrite : HoistRequest := ⟨1, 2, 7, 26, 64, .grouped⟩
theorem checked : rewrite.Correct := rewrite.correct (by decide +kernel)
theorem preserved {α β : Type} (x : rewrite.Input α) (next : rewrite.Output α → β) :
    next (rewrite.before x) = next (rewrite.after x) := checked.in_context x next
end Region0

namespace Region1
def rewrite : DotRequest := ⟨1, 2, 7, 26, 64, 26, .grouped⟩
theorem checked : rewrite.SingleInputs := rewrite.single_inputs (by decide +kernel)
end Region1

namespace Region2
def rewrite : DotRequest := ⟨1, 2, 7, 26, 26, 64, .grouped⟩
theorem checked : rewrite.SingleInputs := rewrite.single_inputs (by decide +kernel)
end Region2

theorem checked : Region0.rewrite.Correct ∧ Region1.rewrite.SingleInputs ∧ Region2.rewrite.SingleInputs := ⟨Region0.checked, ⟨Region1.checked, Region2.checked⟩⟩

#print axioms checked
