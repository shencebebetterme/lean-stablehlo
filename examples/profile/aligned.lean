-- request-sha256 45e8ee89bc8da55a59fb2902c760794015eb6ade72a4c2de75330a121828b65b
-- mlir-sha256 unbound
import StableHLO.Profile
open StableHLO.Profile

def request : Request := ⟨⟨3, 2, 5, ⟨4, 4, 2⟩⟩, ⟨1, 1, 2⟩, ⟨8, 4, 3⟩, ⟨4, 4, 2⟩⟩

theorem count : (request.batch.steps + 1) * (request.width.steps + 1) = 12 := by decide +kernel
theorem checked : request.Preserves :=
  request.iff_probes.mpr (by decide +kernel)
theorem operational : request.Executes := request.iff_executes.mp checked
theorem reads : request.SameReads := Request.same_reads checked
