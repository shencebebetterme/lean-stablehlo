-- request-sha256 79ab9ff730b133b2c1e8cb3c94cbc82c508a196e61724201eadad367fa920c0b
-- mlir-sha256 ed1d157dc7e690fe3d6edc1953ed1fbd47d69e0ace0066cdbe1d2e7a6b76d8df
import StableHLO.Profile
open StableHLO.Profile

def request : Request := ⟨⟨3, 2, 5, ⟨4, 4, 2⟩⟩, ⟨1, 1, 2⟩, ⟨8, 1, 12⟩, ⟨4, 4, 2⟩⟩

theorem count : (request.batch.steps + 1) * (request.width.steps + 1) = 39 := by decide +kernel
theorem witness : request.Witness 0 1 := by decide +kernel
theorem shape : (request.batch.value 0, request.width.value 1) = (1, 9) := by decide +kernel
theorem cause : ¬ request.source.layout.block ∣ 9 := by decide +kernel
theorem checked : ¬ request.Preserves := Request.reject witness
theorem failure : ¬ request.Runs 1 9 :=
  fun h => witness.2.2 ((request.safe_iff_runs ..).mpr h)
theorem operational : ¬ request.Executes :=
  fun h => checked (request.iff_executes.mpr h)
