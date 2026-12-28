import StableHLO.GatherCensus

open StableHLO.Gather

def plan : Request := ⟨[1,3], 4, [1,1], [0,1], [(1,2)]⟩
def bank := ByteArray.mk #[64,65,192,191, 0,0,128,0]
def source := ByteArray.mk #[64,192,65,191, 0,128,0,0]
def sums := ByteArray.mk #[0,0,0,0, 128,255,255,255]

example : plan.Counted := plan.counted (by decide +kernel)
example : plan.Lowered .packed := plan.lowered .packed (by decide +kernel)
example : plan.Lowered .ordered := plan.lowered .ordered (by decide +kernel)
example : plan.verify #[0,2,1,3] source bank sums = true := by decide +kernel
example : plan.scan .raw bank = false := by decide +kernel
example : plan.scan .raw source = true := by decide +kernel
example : Census.unsafeCount (weight bank 4 0) = 2 := by decide +kernel
example : Census.unsafeCount (weight source 4 0) = 0 := by decide +kernel
example : Census.decode (Narrow.ideal (fun _ => 255) 255 (weight bank 4 0)) = 2 := by decide +kernel
example : ¬({plan with depth := 3}).Lowered .packed := fun h => by
  have bad := h.2.1
  contradiction

example : Census.decode (-2147483648) = 1 := by decide +kernel
example : Census.decode 2147483647 = 1 := by decide +kernel
example : Census.decode 0 = 0 := by decide +kernel
example : Census.windows 508 = 1 ∧ Census.windows 510 = 2 := by decide +kernel
example : Census.windows 896 = 2 ∧ Census.windows 4864 = 10 := by decide +kernel
example : Census.windows 65534 = 130 := by decide +kernel
example : Narrow.partialSum 255 255 64 65 = 32767 := by decide +kernel
example : Narrow.partialSum 255 255 (-64) (-65) = -32768 := by decide +kernel
example : Narrow.partialSum 255 255 (-128) 0 = -32640 := by decide +kernel

-- 127 high clamps cancel 128 low clamps on the all-255 anchor.
-- Two disjoint windows of 254 and 1 active pairs still recover all 255.
example : 127 * Narrow.clip (255 * 129) + 128 * Narrow.clip (-255 * 129)
    - 255 * (-129) = 0 := by decide +kernel
example : Census.decode 32768 = 254 ∧ Census.decode 127 = 1 := by decide +kernel

example : ¬∀ (x : Fin 4 → UInt8) (z : UInt8),
    Narrow.ideal x z (weight bank 4 0) = StableHLO.Projection.affine x z (weight bank 4 0) := by
  rw [← Census.exact_iff _ (by decide +kernel)]
  decide +kernel
