import StableHLO

open StableHLO StableHLO.DivMul StableHLO.Binary32.Reciprocal

-- One wide denominator must not alias 1 under a narrowing cast.
example : factor (17179869185#64) = 0#64 ∧ factor (1#32) = 1#32 ∧
    factor (-1#64) = -1#64 ∧ factor (128#32) = 0#32 := by decide +kernel

-- Broadcast indices retain both singleton axes in the output type.
example (x d : Tensor [2] (BitVec 64)) (nz : ∀ i, d i ≠ 0#64) :
    let idx : Index [1, 1, 2] → Index [2] := fun i => Index.tail (Index.tail i)
    (fun i => (1#64).sdiv (d (idx i)) * x (idx i)) =
    (fun i => factor (d (idx i)) * x (idx i)) :=
  preserve (by decide) x d _ _ (fun i => nz _)

example (x d : Tensor [0] (BitVec 32)) :
    (fun i => (1#32).sdiv (d i) * x i) = (fun i => factor (d i) * x i) :=
  preserve (by decide) x d id id (fun i => Fin.elim0 (i 0))

def disputed : Sample := ⟨0x42b60000, 0x41600000, 0x3d924925, 0x40d00000, 0x40d00001, 6, 7⟩
example : disputed.Valid ∧ ¬({disputed with rewritten := 6}).Valid ∧
    ¬({disputed with quotient := 0x40d00001}).Valid ∧
    ¬({disputed with reciprocal := 0x3d924924}).Valid ∧
    ¬({disputed with d := 0}).Valid ∧ ¬({disputed with x := 0x7f800000}).Valid := by
  decide +kernel

-- Tie between adjacent subnormals on either side of an even word.
example : Window 3 2 2 ∧ Window 5 2 2 ∧ ¬Window 3 2 1 ∧ ¬Window 5 2 3 := by
  decide +kernel
