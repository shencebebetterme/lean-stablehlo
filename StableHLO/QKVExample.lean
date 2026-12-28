import StableHLO.QKVContext

/-! Concrete certifiable requests, including a type-correct Q/K swap. -/

namespace StableHLO.QKV.MiniLM

def rewrite : Request := ⟨[16, 64], 384, ⟨384, 384, 384⟩, ⟨0, 384, 768⟩⟩

theorem checked : rewrite.CorrectAffine := rewrite.correct_affine (by decide +kernel)

theorem preserved {β : Type} (encoder : rewrite.Kernel → β) {f : rewrite.Kernel}
    (fits : rewrite.Realizes f) : encoder f = encoder rewrite.reference :=
  checked.in_context encoder fits

def swapped : Request := { rewrite with starts := ⟨384, 0, 768⟩ }

theorem witness : swapped.Different .query := swapped.different .query (by decide +kernel)

theorem rejected : ¬swapped.Correct := witness.refutes

end StableHLO.QKV.MiniLM
