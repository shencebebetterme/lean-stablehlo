import StableHLO.GatherPair

open StableHLO.Gather

-- This 3-cycle distinguishes applying a permutation from its inverse.
def plan : Request := ⟨[1,3], 4, [2,1], [0,2], [(0,1), (1,2)]⟩
def source := ByteArray.mk #[1,2,3,4, 255,254,253,252, 127,128,1,0]
def bank := ByteArray.mk #[3,1,2,4, 253,255,254,252, 1,127,128,0]
def totals := ByteArray.mk #[10,0,0,0, 246,255,255,255, 0,0,0,0]
def dense := #[1,2,0,3]

example : plan.Correct := plan.correct (by decide +kernel)
example : plan.verify dense source bank totals = true := by decide +kernel
example : plan.Packed dense source bank totals :=
  (Request.verify_spec (r := plan) (by decide +kernel : plan.verify dense source bank totals = true)).2
example : plan.verify dense source source totals = false := by decide +kernel
example : plan.verify #[2,0,1,3] source bank totals = false := by decide +kernel
example : plan.verify #[1,1,0,3] source bank totals = false := by decide +kernel
example : plan.verify dense source bank (totals.set! 3 255) = false := by decide +kernel
example : plan.verify dense source bank (totals.push 0) = false := by decide +kernel
example : plan.verify dense source (bank.set! 11 1) totals = false := by decide +kernel
example : plan.Mismatch 0 1 2 := plan.mismatch 0 1 2 (by decide +kernel)
example : ¬({plan with starts := [0,1]}).Formed := by decide +kernel
example : ¬({plan with depth := 65536}).Formed := by decide +kernel
example : ({plan with depth := 65535}).Formed := by decide +kernel
example : readSum (ByteArray.mk #[0,0,0,128]) 0 = -(2^31) := by decide +kernel
example : plan.WrongTotal (-10) 10 := plan.wrong_total (-10) 10 (by decide +kernel)

-- Both ±128 sums fit for raw U8. The signed centered endpoints differ.
example : Lanes.raw.safe 1 127 = true := by decide +kernel
example : Lanes.raw.safe 2 127 = false := by decide +kernel
example : Lanes.raw.safe (-127) (-1) = true := by decide +kernel
example : Lanes.raw.safe (-127) (-2) = false := by decide +kernel
example : Lanes.centered.safe (-128) (-128) = false := by decide +kernel
example : Lanes.centered.safe (-127) (-128) = true := by decide +kernel
example : plan.scan .raw bank = true := by decide +kernel
example : plan.scan .centered bank = true := by decide +kernel
example : plan.scan .centered (bank.set! 11 128) = false := by decide +kernel
example : plan.scan .raw (bank.push 0) = false := by decide +kernel
