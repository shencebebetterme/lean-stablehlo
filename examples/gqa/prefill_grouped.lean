import StableHLO.GQADot
open StableHLO.GQA

def rewrite : DotRequest := ⟨1, 2, 7, 26, 64, 26, .grouped⟩

theorem checked : rewrite.SameInputs := rewrite.same_inputs (by decide +kernel)

#print axioms checked
