import StableHLO.QKV

open StableHLO.QKV
namespace QKV.Tests

-- GQA widths and a large prefix. No enumeration of tensor elements.
def grouped : Request := ⟨[4, 8192], 4096, ⟨4096, 1024, 1024⟩, ⟨0, 4096, 5120⟩⟩
example : grouped.CorrectAffine := grouped.correct_affine (by decide +kernel)

-- The K slice now starts one column before the intended offset.
def overlap : Request := { grouped with starts := ⟨0, 4095, 5120⟩ }
example : overlap.Different .key := overlap.different .key (by decide +kernel)
example : ¬overlap.Correct := (overlap.different .key (by decide +kernel)).refutes

-- A rank-one vector input has the unique scalar frame.
def vector : Request := ⟨[], 131071, ⟨1, 1, 1⟩, ⟨0, 1, 2⟩⟩
example : vector.Correct := vector.correct (by decide +kernel)
example : ¬({ vector with depth := 131072 }).Formed := by decide +kernel
example : ¬({ vector with depth := 0 }).Formed := by decide +kernel
example : ¬({ vector with frame := [1, 0, 2] }).Formed := by decide +kernel
example : ¬({ vector with starts := ⟨0, 1, 3⟩ }).Formed := by decide +kernel

end QKV.Tests
