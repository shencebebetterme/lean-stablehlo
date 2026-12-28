import StableHLO.GQACache
import StableHLO.GQADot

/-! The two cache lanes below hold K and V for a single sequence. -/

namespace StableHLO.GQA.Qwen

def cache (step : Nat) (order : Route := .grouped) : CacheRequest :=
  ⟨2, 2, 7, 64, 64, step, order⟩

def scores (rows length : Nat) : DotRequest := ⟨1, 2, 7, rows, 64, length, .grouped⟩
def context (rows length : Nat) : DotRequest := ⟨1, 2, 7, rows, length, 64, .grouped⟩

theorem prefill : (cache 26).Correct := (cache 26).correct (by decide +kernel)
theorem decode : (cache 1).Correct := (cache 1).correct (by decide +kernel)

theorem both_products (s n : Nat) (hs : 0 < s) (hn : 0 < n) :
    (scores s n).SameInputs ∧ (context s n).SameInputs := by
  constructor <;> apply DotRequest.same_inputs <;>
    simp [scores, context, DotRequest.Formed, Route.Compatible, hs, hn]

theorem rejected : ¬(cache 1 .tiled).Correct :=
  ((cache 1 .tiled).different (by decide +kernel)).refutes

def wrongHeads : List Nat :=
  ((List.finRange (2 * 7)).filter fun q =>
    (Route.tiled.split (h := 2) (g := 7) q).1 != outer q).map Fin.val

theorem wrong_heads : wrongHeads = [1, 3, 5, 8, 10, 12] := by decide +kernel

end StableHLO.GQA.Qwen
