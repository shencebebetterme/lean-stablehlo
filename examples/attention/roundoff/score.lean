import StableHLO.RoundingOrder
open StableHLO.Binary32 StableHLO.Reduction

def score : Sample :=
  ⟨[
    (0x3f800000, 0x4b800000),
    (0x3f800000, 0x3f800000),
    (0x3f800000, 0xcb800000),
    (0x3f800000, 0x00000000),
    (0x3f800000, 0x00000000),
    (0x3f800000, 0x00000000),
    (0x3f800000, 0x00000000),
    (0x3f800000, 0x00000000)
  ], 1, 1, 0x3f800000⟩

theorem checked :
    score.Correct ∧ score.inputs = (Cancellation.terms 5).map (fun w => (0x3f800000, w)) ∧
    ∃ l r : Schedule Nat, l.inputs = score.inputs.map Prod.snd ∧ r.inputs = score.inputs.map Prod.snd ∧
      RoundedSum l 0 ∧ RoundedSum r score.nearest ∧ scaled 0 ≠ scaled score.nearest :=
  ⟨score.correct (by decide +kernel), rfl, Cancellation.schedules 5⟩

#print axioms checked
