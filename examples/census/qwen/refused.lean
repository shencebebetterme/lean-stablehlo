import StableHLO.GatherPair
open StableHLO.Gather

theorem checked : ¬ Lanes.Fits (Lanes.pair .raw (-44) (-127)
    Lanes.raw.probe Lanes.raw.probe) :=
  Lanes.witness .raw (-44) (-127) (by decide +kernel)

#print axioms checked
