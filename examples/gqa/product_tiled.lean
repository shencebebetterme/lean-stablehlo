import StableHLO.GQADot
open StableHLO.GQA

def rewrite : DotRequest := ⟨1, 2, 7, 1, 64, 27, .tiled⟩

theorem checked : rewrite.Mismatch := rewrite.mismatch (by decide +kernel)
theorem rejected : ¬rewrite.SameInputs := checked.refutes

#print axioms checked
