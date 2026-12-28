import StableHLO.Reciprocal
open StableHLO.Binary32.Reciprocal

/- One row per pair of positive magnitudes. Sample.Correct covers both signs.
   The capture checks the multiplicities and positions against the actual files. -/
def rows : List (Nat × Sample) :=
  [(25, ⟨0x3d530000, 0x3a54a953, 0x449a15d6, 0x427e0000, 0x427dffff, 64, 63⟩),
   (6, ⟨0x3d960000, 0x3a972e5d, 0x4458bf25, 0x427e0000, 0x427dffff, 64, 63⟩),
   (9, ⟨0x3dbe0000, 0x3abf7efe, 0x442b1da4, 0x427e0000, 0x427dffff, 64, 63⟩),
   (2, ⟨0x3dd30000, 0x3ad4a953, 0x441a15d6, 0x427e0000, 0x427dffff, 64, 63⟩),
   (6, ⟨0x3dd70000, 0x3ad8b163, 0x441737f6, 0x427e0000, 0x427dffff, 64, 63⟩),
   (18, ⟨0x3dd80000, 0x3ad9b367, 0x441684bd, 0x427e0000, 0x427dffff, 64, 63⟩),
   (2, ⟨0x3df00000, 0x3af1e3c8, 0x44077777, 0x427e0000, 0x427dffff, 64, 63⟩),
   (5, ⟨0x3e100000, 0x3b112245, 0x43e1c71c, 0x427dffff, 0x427e0000, 63, 64⟩),
   (1, ⟨0x3e180000, 0x3b193265, 0x43d5e50d, 0x427e0000, 0x427dffff, 64, 63⟩),
   (4, ⟨0x3e1c0000, 0x3b1d3a75, 0x43d06906, 0x427e0000, 0x427dffff, 64, 63⟩),
   (1, ⟨0x3e3e0000, 0x3b3f7efe, 0x43ab1da4, 0x427e0000, 0x427dffff, 64, 63⟩),
   (4, ⟨0x3e530000, 0x3b54a953, 0x439a15d6, 0x427e0000, 0x427dffff, 64, 63⟩),
   (1, ⟨0x3e580000, 0x3b59b367, 0x439684bd, 0x427e0000, 0x427dffff, 64, 63⟩),
   (1, ⟨0x3e5f0000, 0x3b60c183, 0x4391cb31, 0x427e0000, 0x427dffff, 64, 63⟩),
   (2, ⟨0x3e610000, 0x3b62c58b, 0x43907f6e, 0x427e0000, 0x427dffff, 64, 63⟩),
   (1, ⟨0x3e710000, 0x3b72e5cc, 0x4386e791, 0x427e0000, 0x427dffff, 64, 63⟩),
   (3, ⟨0x3e950000, 0x3b962c59, 0x435a338b, 0x427dffff, 0x427e0000, 63, 64⟩),
   (11, ⟨0x3f1d0000, 0x3c1e3c79, 0x42cf1532, 0x427e0000, 0x427dffff, 64, 63⟩)]

theorem checked :
    rows.length = 18 ∧ (rows.map Prod.fst).sum = 102 ∧
    ∀ p ∈ rows, 0 < p.1 ∧ p.2.Correct ∧ p.2.direct ≠ p.2.rewritten := by
  have evidence : rows.length = 18 ∧ (rows.map Prod.fst).sum = 102 ∧
      ∀ p ∈ rows, 0 < p.1 ∧ p.2.Valid ∧ p.2.direct ≠ p.2.rewritten := by decide +kernel
  refine ⟨evidence.1, evidence.2.1, ?_⟩
  intro p hp
  obtain ⟨pos, ok, diff⟩ := evidence.2.2 p hp
  exact ⟨pos, p.2.correct ok, diff⟩

#print axioms checked
