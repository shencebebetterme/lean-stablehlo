import StableHLO.GatherBuffer
open StableHLO.Gather

def rewrite : Request :=
  ⟨[1, 3], 4, [2, 1], [0, 2], [[(0, 1), (1, 2)]].flatten⟩

theorem checked : rewrite.Mismatch 0 (1) (2) :=
  rewrite.mismatch 0 (1) (2) (by decide +kernel)

theorem machine : rewrite.MachineMismatch 0 (1) (2) := checked.machine

#print axioms checked
