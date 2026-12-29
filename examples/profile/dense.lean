import StableHLO.Profile
open StableHLO.Profile

def request : Request := ⟨⟨3, 2, 5, ⟨4, 4, 2⟩⟩, ⟨1, 1, 2⟩, ⟨8, 1, 12⟩, ⟨4, 4, 2⟩⟩

theorem witness : request.Witness 0 1 := by decide +kernel
theorem shape : (request.batch.value 0, request.width.value 1) = (1, 9) := by decide +kernel
theorem checked : ¬ request.Preserves := Request.reject witness
