import StableHLO.GatherCensus
open StableHLO.Gather

def rewrite : Request :=
  ⟨[1, 3], 4, [2, 1], [0, 2], [[(0, 1), (1, 2)]].flatten⟩

theorem checked : rewrite.Lowered .ordered :=
  rewrite.lowered .ordered (by decide +kernel)

#print axioms checked
