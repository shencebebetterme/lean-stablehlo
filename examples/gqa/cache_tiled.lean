import StableHLO.GQACache
open StableHLO.GQA

def rewrite : CacheRequest := ⟨2, 2, 7, 64, 64, 1, .tiled⟩

theorem checked : rewrite.Different := rewrite.different (by decide +kernel)
theorem rejected : ¬rewrite.Correct := checked.refutes

#print axioms checked
