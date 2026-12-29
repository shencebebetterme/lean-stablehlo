import StableHLO.Profile
open StableHLO.Profile

def request : Request := ⟨⟨3, 2, 5, ⟨4, 4, 2⟩⟩, ⟨1, 1, 2⟩, ⟨8, 4, 3⟩, ⟨4, 4, 2⟩⟩

theorem checked : request.Preserves :=
  request.iff_probes.mpr (by decide +kernel)
