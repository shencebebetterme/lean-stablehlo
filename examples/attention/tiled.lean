import StableHLO.GQAInline
open StableHLO.GQA

namespace Region0
def rewrite : HoistRequest := ⟨1, 2, 7, 26, 64, .tiled⟩
theorem checked : rewrite.Different := rewrite.different (by decide +kernel)
theorem rejected : ¬rewrite.Correct := checked.refutes
end Region0

theorem checked : Region0.rewrite.Different := Region0.checked

#print axioms checked
