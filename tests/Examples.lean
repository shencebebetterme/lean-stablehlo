import StableHLO

open StableHLO

namespace Examples

-- A 3-cycle can preserve the shape while moving values.
abbrev cube : Shape := [2, 2, 2]

def cycle : Permutation cube cube where
  perm d := ⟨(d.val + 1) % 3, Nat.mod_lt _ (by decide)⟩
  inv d := ⟨(d.val + 2) % 3, Nat.mod_lt _ (by decide)⟩
  left := by decide
  right := by decide
  dims := by decide

def numbered : Tensor cube Nat := fun i => i.encode.val

example (x : Tensor cube Nat) : transpose cycle.reverse (transpose cycle x) = x :=
  transpose_inverse cycle x

-- Flattened result position 1 is [0,0,1]. Two cycles read [0,1,0].
example : transpose cycle (transpose cycle numbered) (Index.decode cube ⟨1, by decide⟩) = 2 :=
  by decide

example : transpose cycle (transpose cycle numbered) ≠ numbered := by
  intro h
  have hne : transpose cycle (transpose cycle numbered) (Index.decode cube ⟨1, by decide⟩) ≠
      numbered (Index.decode cube ⟨1, by decide⟩) := by decide
  exact hne (congrFun h _)

example : (Index.encode Index.scalar).val = 0 := by decide
example (j : Index [2, 0, 3]) : False := Fin.elim0 j.encode

-- The output stays a cube in either direction. Using the forward
-- permutation for the broadcast would map [0,1] to [1,2] instead of [2,0].
def broadcastCycle (dims : List Nat) : Request :=
  ⟨[2, 2], [.broadcastInDim cube [0, 1], .transpose cube [1, 2, 0]],
    [.broadcastInDim cube dims]⟩

example : (broadcastCycle [2, 0]).Equivalent :=
  Request.equivalent_of_result _ 0 (by decide +kernel)

example : (broadcastCycle [1, 2]).Different [0, 0, 1] [1, 0] [0, 1] :=
  Request.different_of_result _ 0 _ _ _ (by decide +kernel)

end Examples
