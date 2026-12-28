import StableHLO

open StableHLO.Reduction

namespace ReductionExamples

def sums : Request :=
  ⟨.sumI8, [8388608, 0, 8388608], [[8388608, 128], [0, 128], [8388608, 128]],
    [16777216, 128], [128], 0, [0], 0, .merge (.merge (.arg 0) (.arg 1)) (.arg 2)⟩

-- At the limit every parenthesization fits. No rows are enumerated here.
example : sums.Correct := sums.correct (by decide +kernel)

example : ¬ { sums with
    rows := [8388608, 1, 8388608]
    inputs := [[8388608, 128], [1, 128], [8388608, 128]]
    joined := [16777217, 128] }.Valid :=
  by decide +kernel

example : ¬ { sums with initial := 1 }.Valid := by decide +kernel
example : ¬ { sums with dimensions := [1] }.Valid := by decide +kernel
example : ¬ { sums with axis := 1 }.Valid := by decide +kernel
example : ¬ { sums with joined := [16777215, 128] }.Valid := by decide +kernel
example : ¬ { sums with target := .merge (.arg 0) (.merge (.arg 1) (.arg 1)) }.Valid :=
  by decide +kernel
example : ¬ { sums with target := .merge (.arg 1) (.merge (.arg 0) (.arg 2)) }.Valid :=
  by decide +kernel

-- A pair of empty vectors can still yield a scalar identity.
def emptyAll : Request :=
  ⟨.allI1, [0, 0], [[0], [0]], [0], [], 0, [0], 1, .merge (.arg 0) (.arg 1)⟩
example : emptyAll.Correct := emptyAll.correct (by decide +kernel)

-- A noncommutative monoid still admits the order-preserving rewrite.
def notes : Reducer (List Nat) :=
  ⟨(· ++ ·), [], List.append_assoc, List.nil_append, List.append_nil⟩
example : notes.fold [[1], [2]] ≠ notes.fold [[2], [1]] := by decide

end ReductionExamples
