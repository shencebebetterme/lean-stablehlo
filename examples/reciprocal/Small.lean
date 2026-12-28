import StableHLO.Reciprocal
open StableHLO.Binary32.Reciprocal

/- Each row contains x, divisor, reciprocal, quotient, product and their
   two integral codes. The first five entries are binary32 bit patterns. -/
def fiveThirds : Sample :=
  ⟨0x40a00000, 0x40400000, 0x3eaaaaab, 0x3fd55555, 0x3fd55556, 2, 2⟩
def byFourteen : Sample :=
  ⟨0x42b60000, 0x41600000, 0x3d924925, 0x40d00000, 0x40d00001, 6, 7⟩
def byThirty : Sample :=
  ⟨0x42960000, 0x41f00000, 0x3d088889, 0x40200000, 0x40200001, 2, 3⟩

theorem checked :
    fiveThirds.Correct ∧ byFourteen.Correct ∧ byThirty.Correct ∧
    fiveThirds.product = fiveThirds.quotient + 1 ∧ fiveThirds.direct = fiveThirds.rewritten ∧
    byFourteen.product = byFourteen.quotient + 1 ∧ byFourteen.direct + 1 = byFourteen.rewritten ∧
    byThirty.product = byThirty.quotient + 1 ∧ byThirty.direct + 1 = byThirty.rewritten :=
  ⟨fiveThirds.correct (by decide +kernel), byFourteen.correct (by decide +kernel),
   byThirty.correct (by decide +kernel), by decide +kernel⟩

#print axioms checked
