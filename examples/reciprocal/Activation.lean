import StableHLO.Reciprocal
open StableHLO.Binary32.Reciprocal

def sample : Sample := ⟨0x3e1476fc, 0x3d29ac8e, 0x41c11f8c, 0x40600000, 0x405fffff, 4, 3⟩

theorem checked : sample.Correct ∧ sample.direct + 171 = 175 ∧
    sample.rewritten + 171 = 174 ∧ sample.direct ≠ sample.rewritten :=
  ⟨sample.correct (by decide +kernel), by decide +kernel⟩

#print axioms checked
