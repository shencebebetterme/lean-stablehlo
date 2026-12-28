import StableHLO.GQADot
open StableHLO.GQA

def rewrite : DotRequest := ⟨1, 2, 7, 26, 64, 26, .tiled⟩

theorem checked : rewrite.Mismatch := rewrite.mismatch (by decide +kernel)
theorem rejected : ¬rewrite.SameInputs := checked.refutes

#print axioms checked
