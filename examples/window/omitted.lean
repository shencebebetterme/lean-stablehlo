import StableHLO.Window
-- input-sha256 45595e02660e604eefbde923adf36cab60ef8e1836ad80996a5be4b6ec774417
namespace WindowReplay
open StableHLO.Window
set_option maxHeartbeats 16000000
set_option maxRecDepth 64000

def sample : Record :=
  ⟨⟨⟨4, 5⟩, ⟨3, 3⟩, ⟨3, 2⟩, ⟨-4, 0, false⟩, ⟨0, 7, true⟩, ⟨-4, 4, true⟩, ⟨-6, 5, true⟩⟩,
   ⟨-1, 7, 1, -1⟩, [[3, 9, 11, -9, 30], [1, 2, 0, 0, 0], [5, 7, -7, 9, 5], [8, 0, 11, -9, 30]], [[11, -9, 30], [11, -9, 30], [11, -9, 30]],
   ⟨⟨[[3, 9, 11, -9, 30], [1, 2, 11, -9, 30], [5, 7, 11, -9, 30], [8, 0, 11, -9, 30]], [[-9, 30], [-9, 30], [-9, 30]]⟩, ⟨[[0, 1, 2, 3, 4], [5, 6, 20, 21, 22], [10, 11, 23, 24, 25], [15, 16, 26, 27, 28]], [[21, 22], [24, 25], [27, 28]]⟩⟩,
   ⟨⟨[[3, 9, 11, -9, 30], [1, 2, 11, -9, 30], [5, 7, 11, -9, 30], [8, 0, 11, -9, 30]], [[-9, 30], [-9, 30], [-9, 30]]⟩, ⟨[[0, 1, 20, 21, 22], [5, 6, 23, 24, 25], [10, 11, 26, 27, 28], [15, 16, 17, 18, 19]], [[24, 25], [27, 28], [18, 19]]⟩⟩⟩

theorem rejected : check sample = false := by decide +kernel
theorem replayed : sample.replay = true := by decide +kernel
theorem mismatch : ¬sample.plan.Equivalent := inequivalent replayed rejected
theorem differing : sample.plan.Disagrees ⟨-1, 7, 1, -1⟩ .cache ⟨0, 2⟩ := by decide +kernel
theorem codes :
    ((sample.plan.reference ⟨-1, 7, 1, -1⟩ Origin.original Origin.patch).port .cache
      ⟨0, 2⟩).code sample.plan = 2 ∧
    ((sample.plan.deployed ⟨-1, 7, 1, -1⟩ Origin.original Origin.patch).port .cache
      ⟨0, 2⟩).code sample.plan = 20 := by decide +kernel
theorem masked : sample.source.words = sample.target.words ∧
    sample.source.probe ≠ sample.target.probe := by decide +kernel
end WindowReplay
