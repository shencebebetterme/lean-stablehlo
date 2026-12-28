import StableHLO.GatherPair

/-!
A four-column reduction of the observed Qwen failure. The first two packed
slots are the measured u8/i8 pair. The other two stand for the remaining
centered contribution of 6. The signed-dot contract permits this packing.
A second narrowing to signed 16 bits after every pair does not.
-/

open StableHLO.Projection StableHLO.Gather

def rewrite : Request := ⟨[1, 1], 4, [1], [0], [(1, 2)]⟩
def source := ByteArray.mk #[249, 6, 129, 0]
def packed := ByteArray.mk #[249, 129, 6, 0]
def sums := ByteArray.mk #[128, 255, 255, 255]
def x (i : Fin 4) : UInt8 := if i.val = 2 then 254 else 253

def saturate (n : Int) : Int := max (-32768) (min 32767 n)

def paired (u : Fin 4 → UInt8) (w : Row 4) : Int :=
  let p := fun i => (u i).toNat * (w i).toInt
  saturate (p 0 + p 1) + saturate (p 2 + p 3) - 253 * columnSum w

theorem checked :
    rewrite.Correct ∧ rewrite.verify #[0, 2, 1, 3] source packed sums = true :=
  ⟨rewrite.correct (by decide +kernel), by decide +kernel⟩

theorem guards :
    rewrite.scan .raw source = true ∧ rewrite.scan .raw packed = false ∧
    rewrite.scan .centered packed = true := by decide +kernel

theorem saturated :
    let old := weight source 4 0
    let new := weight packed 4 0
    let ordered := x ∘ order rewrite.swaps
    affine ordered 253 old = 6 ∧ affine x 253 new = 6 ∧
    paired ordered old = 6 ∧ paired x new = 1140 := by
  decide +kernel

#print axioms checked
#print axioms guards
#print axioms saturated
