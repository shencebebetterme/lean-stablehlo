import StableHLO.GatherPair
open StableHLO.Gather

theorem checked : ¬ Lanes.Fits (Lanes.pair .raw (-127) (-7)
    Lanes.raw.probe Lanes.raw.probe) :=
  Lanes.witness .raw (-127) (-7) (by decide +kernel)

#print axioms checked
