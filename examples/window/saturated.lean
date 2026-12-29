import StableHLO.Window
-- input-sha256 9c5fb6ebe3513da44b3bc0635f3f31aba059ce77527a6ccde328ce327c33e3ea
namespace WindowReplay
open StableHLO.Window
set_option maxHeartbeats 16000000
set_option maxRecDepth 64000

def sample : Record :=
  ⟨⟨⟨5, 3⟩, ⟨5, 2⟩, ⟨1, 2⟩, ⟨-6, 5, false⟩, ⟨0, 8, false⟩, ⟨-9, -5, false⟩, ⟨0, 5, false⟩⟩,
   ⟨-2, 8, -8, 4⟩, [[1, -2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12], [13, 14, 15]], [[-2147483648, 2147483647], [91, 92], [81, 82], [71, 72], [61, 62]],
   ⟨⟨[[1, -2147483648, 2147483647], [4, 91, 92], [7, 81, 82], [10, 71, 72], [13, 61, 62]], [[-2147483648, 2147483647]]⟩, ⟨[[0, 15, 16], [3, 17, 18], [6, 19, 20], [9, 21, 22], [12, 23, 24]], [[15, 16]]⟩⟩,
   ⟨⟨[[1, -2147483648, 2147483647], [4, 91, 92], [7, 81, 82], [10, 71, 72], [13, 61, 62]], [[-2147483648, 2147483647]]⟩, ⟨[[0, 15, 16], [3, 17, 18], [6, 19, 20], [9, 21, 22], [12, 23, 24]], [[15, 16]]⟩⟩⟩

theorem checked : check sample = true := by decide +kernel
theorem result : Correct sample := StableHLO.Window.sound checked
theorem optimal : sample.plan.Least := least result (by decide +kernel)
end WindowReplay
