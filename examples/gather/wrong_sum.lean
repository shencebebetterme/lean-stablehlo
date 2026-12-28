import StableHLO.GatherBuffer
open StableHLO.Gather

def rewrite : Request :=
  ⟨[1, 3], 4, [2, 1], [0, 2], [[(0, 1), (1, 2)]].flatten⟩

theorem checked : rewrite.WrongTotal (10) (11) :=
  rewrite.wrong_total (10) (11) (by decide +kernel)

#print axioms checked
