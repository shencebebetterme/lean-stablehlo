import StableHLO.GatherPair
open StableHLO.Gather

def rewrite : Request :=
  ⟨[1, 3], 4, [2, 1], [0, 2], [[(0, 1), (1, 2)]].flatten⟩

theorem checked : rewrite.Correct :=
  rewrite.correct (by decide +kernel)

theorem guarded (m : Lanes) : rewrite.Guarded m :=
  rewrite.guarded m checked.1

#print axioms checked
