import StableHLO.QKVContext
open StableHLO.QKV

def rewrite : Request :=
  ⟨[16, 64], 384, ⟨384, 384, 384⟩, ⟨0, 384, 768⟩⟩

theorem checked : rewrite.CorrectAffine := rewrite.correct_affine (by decide +kernel)

theorem preserved {β : Type} (context : rewrite.Kernel → β) {f : rewrite.Kernel}
    (fits : rewrite.Realizes f) : context f = context rewrite.reference :=
  checked.in_context context fits

#print axioms checked
