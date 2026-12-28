import StableHLO
open StableHLO.Reduction

def rewrite : Request where
  kind := .sumI8
  rows := [4194304, 4194304, 4194304, 4194304]
  inputs := [[4194304, 128], [4194304, 128], [4194304, 128], [4194304, 128]]
  joined := [16777216, 128]
  output := [128]
  axis := 0
  dimensions := [0]
  initial := 0
  target := (.merge (.merge (.arg 0) (.arg 1)) (.merge (.arg 2) (.arg 3)))

theorem checked : rewrite.Correct := rewrite.correct (by decide +kernel)

#print axioms checked
