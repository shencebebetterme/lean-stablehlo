import StableHLO.GQACache
open StableHLO.GQA

def rewrite : CacheRequest := ⟨2, 2, 7, 64, 64, 1, .grouped⟩

theorem checked : rewrite.Correct := rewrite.correct (by decide +kernel)

#print axioms checked
