import StableHLO.Window
-- input-sha256 6da1e9260a44b38727a7149368c1f0f2d282e13f5cefef6086e8d5b66adf2a59
namespace WindowReplay
open StableHLO.Window
set_option maxHeartbeats 16000000
set_option maxRecDepth 64000

def sample : Record :=
  ⟨⟨⟨4, 5⟩, ⟨3, 3⟩, ⟨3, 2⟩, ⟨-4, 0, true⟩, ⟨0, 7, true⟩, ⟨-4, 4, true⟩, ⟨-6, 5, true⟩⟩,
   ⟨-1, 7, 1, -1⟩, [[3, 9, 11, -9, 30], [1, 2, 0, 0, 0], [5, 7, -7, 9, 5], [8, 0, 11, -9, 30]], [[11, -9, 30], [11, -9, 30], [11, -9, 30]],
   ⟨⟨[[3, 9, 11, -9, 30], [1, 2, 11, -9, 30], [5, 7, 11, -9, 30], [8, 0, 11, -9, 30]], [[-9, 30], [-9, 30], [-9, 30]]⟩, ⟨[[0, 1, 2, 3, 4], [5, 6, 20, 21, 22], [10, 11, 23, 24, 25], [15, 16, 26, 27, 28]], [[21, 22], [24, 25], [27, 28]]⟩⟩,
   ⟨⟨[[3, 9, 11, -9, 30], [1, 2, 11, -9, 30], [5, 7, 11, -9, 30], [8, 0, 11, -9, 30]], [[-9, 30], [-9, 30], [-9, 30]]⟩, ⟨[[0, 1, 2, 3, 4], [5, 6, 20, 21, 22], [10, 11, 23, 24, 25], [15, 16, 26, 27, 28]], [[21, 22], [24, 25], [27, 28]]⟩⟩⟩

theorem checked : check sample = true := by decide +kernel
theorem result : Correct sample := StableHLO.Window.sound checked
end WindowReplay
