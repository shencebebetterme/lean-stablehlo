import StableHLO.Binary32
import StableHLO.Intervention
import StableHLO.GQAExample

open StableHLO.GQA StableHLO.KVCache

-- Empty cache, mixed prefill and decode sizes, and the last legal slot.
def start : State 4 Nat Nat := ⟨0, fun _ => 99, fun _ => 37⟩
def blocks : List (Block Nat) :=
  [⟨2, fun i => i.val + 10⟩, ⟨1, fun _ => 12⟩, ⟨1, fun _ => 13⟩]

example : ∃ next, start.run .incremental (· * 2) blocks = some next ∧
    next.Valid (· * 2) [10, 11, 12, 13] := by
  exact (State.empty (· * 2) start.compact start.expanded).trace .incremental blocks
    (by decide +kernel)

example : adjusted 4 1 (-1) = 0 ∧ adjusted 4 1 5 = 3 := by decide +kernel

-- An uninitialized live entry would make the incremental rewrite unsound.
def stale : State 2 Nat Nat := ⟨1, fun _ => 1, fun _ => 0⟩
example :
    ((stale.advance .rebuild id ⟨1, fun _ => 9⟩).map (·.expanded 0)) = some 1 ∧
    ((stale.advance .incremental id ⟨1, fun _ => 9⟩).map (·.expanded 0)) = some 0 :=
  by decide +kernel

-- Single-head and single-group layouts are insensitive to tiling order.
def multiQuery : CacheRequest := ⟨1, 1, 16, 2048, 128, 1, .tiled⟩
example : multiQuery.Correct := multiQuery.correct (by decide +kernel)
def multiHead : DotRequest := ⟨1, 32, 1, 64, 128, 4096, .tiled⟩
example : multiHead.SameInputs := multiHead.same_inputs (by decide +kernel)
example : ¬(Qwen.cache 0).Formed := by decide +kernel
example : ¬(Qwen.cache 65).Formed := by decide +kernel
example : ¬({ multiQuery with capacity := 2147483648 }).Formed := by decide +kernel
example : (Qwen.cache 26 .tiled).Different := (Qwen.cache 26 .tiled).different (by decide +kernel)
def badDot := { Qwen.scores 1 27 with layout := Route.tiled }
example : ¬badDot.SameInputs := (badDot.mismatch (by decide +kernel)).refutes

-- A repeated label in the interior need not form a monotone interval.
example :
    StableHLO.Intervention.seek (fun i => [785, 40, 785, 1249][i]?.getD 0) 0 3 = 0 :=
  by decide +kernel

namespace StableHLO.Binary32
example : units 0 = 0 ∧ units 0x80000000 = 0 ∧ units 1 = 1 ∧ units 0x80000001 = -1 :=
  by decide +kernel
example : units 0x007fffff + 1 = units 0x00800000 ∧
    units 0x3f800000 = 2 ^ 149 ∧ units 0xbf800000 = -(2 ^ 149) := by decide +kernel
example : Finite 0x7f7fffff ∧ Finite 0xff7fffff ∧ ¬Finite 0x7f800000 ∧
    ¬Finite 0xff800000 ∧ ¬Finite 0x7fc00000 ∧ ¬Finite 0x100000000 := by decide +kernel
-- The exact midpoint is outside both strict certificates.
example : ¬Inside (3 * 2 ^ 148) 1 ∧ ¬Inside (3 * 2 ^ 148) 2 := by decide +kernel
example : (Sample.mk [(0x3f800000, 0x3f800000)] 1 1 0x3f800000).Correct :=
  Sample.correct _ (by decide +kernel)
end StableHLO.Binary32
