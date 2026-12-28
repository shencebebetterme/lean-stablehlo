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
