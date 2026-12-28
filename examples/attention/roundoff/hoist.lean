import StableHLO.GQAInline
open StableHLO.GQA

namespace Region0
def rewrite : HoistRequest := ⟨2, 2, 2, 2, 8, .grouped⟩
theorem checked : rewrite.Correct := rewrite.correct (by decide +kernel)
theorem preserved {α β : Type} (x : rewrite.Input α) (next : rewrite.Output α → β) :
    next (rewrite.before x) = next (rewrite.after x) := checked.in_context x next
end Region0

theorem checked : Region0.rewrite.Correct := Region0.checked

#print axioms checked
