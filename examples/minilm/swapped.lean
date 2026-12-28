import StableHLO.QKVContext
open StableHLO.QKV

def rewrite : Request :=
  ⟨[16, 64], 384, ⟨384, 384, 384⟩, ⟨384, 0, 768⟩⟩

theorem checked : rewrite.Different .query := rewrite.different .query (by decide +kernel)
theorem rejected : ¬rewrite.Correct := checked.refutes

#print axioms checked
