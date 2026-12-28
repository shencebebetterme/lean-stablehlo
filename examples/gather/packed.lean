import StableHLO.GatherBuffer
open StableHLO.Gather

def rewrite : Request :=
  ⟨[1, 3], 4, [2, 1], [0, 2], [[(0, 1), (1, 2)]].flatten⟩

theorem checked : rewrite.Correct :=
  rewrite.correct (by decide +kernel)

#print axioms checked
