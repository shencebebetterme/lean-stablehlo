import StableHLO.Index

/-!
# Finite KV buffers with a live prefix

A tape holds time-indexed frames. A frame may itself be a tensor of keys
or values. Slots at and beyond the live length are unobservable. A caller
must reject a write that would overrun capacity before executing StableHLO,
whose dynamic_update_slice would silently clamp the start index.
-/

namespace StableHLO.KVCache
variable {α β : Type} {c n : Nat}

abbrev Tape (c : Nat) (α : Type) := Fin c → α

/-- StableHLO's adjusted nonnegative start for a single time axis. -/
def adjusted (capacity size : Nat) (start : Int) : Nat :=
  min start.toNat (capacity - size)

theorem adjusted_exact (start : Nat) (fits : start + n ≤ c) :
    adjusted c n start = start := by
  simp [adjusted]
  omega

def dynamicSlice (buf : Tape c α) (n : Nat) (start : Int) (fits : n ≤ c) : Tape n α :=
  fun i => buf ⟨adjusted c n start + i.val, by
    have := Nat.min_le_right start.toNat (c - n)
    unfold adjusted
    omega⟩

def update (buf : Tape c α) (x : Tape n α) (start : Int) : Tape c α := fun i =>
  let base := adjusted c n start
  if h : base ≤ i.val ∧ i.val < base + n then
    x ⟨i.val - base, by omega⟩
  else buf i

/-- A legal write followed by a read at the same cursor recovers the block. -/
theorem read_update (buf : Tape c α) (x : Tape n α) (start : Nat)
    (fits : start + n ≤ c) :
    dynamicSlice (update buf x start) n start (by omega) = x := by
  funext i
  simp only [dynamicSlice, update, adjusted_exact start fits]
  rw [dite_eq_left (by omega)]
  apply congrArg x
  apply Fin.ext
  simp

theorem unchanged (buf : Tape c α) (x : Tape n α) (start : Nat)
    (fits : start + n ≤ c) (i : Fin c) (outside : i.val < start ∨ start + n ≤ i.val) :
    update buf x start i = buf i := by
  simp only [update, adjusted_exact start fits]
  rw [dite_eq_right (by omega)]

/-- Explicit failure of appending without a capacity guard. A write at 3
    of two slots in a four-slot buffer overwrites slot 2. -/
theorem clamp_overwrites :
    adjusted 4 2 3 = 2 ∧
    update (fun i : Fin 4 => i.val) (fun _ : Fin 2 => 9) 3 2 = 9 := by decide +kernel

structure Block (α : Type) where
  size : Nat
  values : Tape size α

def Block.items (x : Block α) := List.ofFn x.values

@[simp] theorem Block.length (x : Block α) : x.items.length = x.size := List.length_ofFn

/-- Relate the physical buffer to a logically unbounded list of frames. -/
def Represents (buf : Tape c α) (xs : List α) : Prop :=
  xs.length ≤ c ∧ ∀ (i : Fin c) (h : i.val < xs.length), buf i = xs[i.val]

theorem Represents.read {buf : Tape c α} {xs : List α} (h : Represents buf xs) :
    List.ofFn (dynamicSlice buf xs.length 0 h.1) = xs := by
  apply List.ext_getElem
  · simp
  · intro i _ hi
    rw [List.getElem_ofFn]
    simp only [dynamicSlice, adjusted, Int.toNat_zero, Nat.zero_min, Nat.zero_add]
    exact h.2 _ hi

theorem Represents.map {buf : Tape c α} {xs : List α} (h : Represents buf xs) (f : α → β) :
    Represents (f ∘ buf) (xs.map f) := by
  refine ⟨by simpa using h.1, ?_⟩
  intro i hi
  rw [List.getElem_map]
  exact congrArg f (h.2 i (by simpa using hi))

theorem Represents.append {buf : Tape c α} {xs : List α} (h : Represents buf xs)
    (x : Tape n α) (fits : xs.length + n ≤ c) :
    Represents (update buf x xs.length) (xs ++ List.ofFn x) := by
  refine ⟨by simpa using fits, ?_⟩
  intro i hi
  simp only [List.length_append, List.length_ofFn] at hi
  by_cases before : i.val < xs.length
  · rw [unchanged buf x xs.length fits i (.inl before), List.getElem_append_left before]
    exact h.2 i before
  · rw [List.getElem_append_right (by omega), List.getElem_ofFn]
    simp only [update, adjusted_exact xs.length fits]
    rw [dite_eq_left (by omega)]

inductive Strategy where
  | rebuild
  | incremental

structure State (c : Nat) (α β : Type) where
  live : Nat
  compact : Tape c α
  expanded : Tape c β

namespace State

/-- No assumption on unused slots in either buffer. -/
def Valid (f : α → β) (s : State c α β) (xs : List α) : Prop :=
  s.live = xs.length ∧ Represents s.compact xs ∧ Represents s.expanded (xs.map f)

theorem empty (f : α → β) (raw : Tape c α) (view : Tape c β) :
    Valid f ⟨0, raw, view⟩ [] := by simp [Valid, Represents]

def advance (strategy : Strategy) (f : α → β) (s : State c α β) (x : Block α) :
    Option (State c α β) :=
  if s.live + x.size ≤ c then
    let raw := update s.compact x.values s.live
    let view := match strategy with
      | .rebuild => f ∘ raw
      | .incremental => update s.expanded (f ∘ x.values) s.live
    some ⟨s.live + x.size, raw, view⟩
  else none

theorem overflow_iff (strategy : Strategy) (f : α → β) (s : State c α β) (x : Block α) :
    s.advance strategy f x = none ↔ c < s.live + x.size := by
  unfold advance
  split <;> simp_all <;> omega

theorem Valid.step {f : α → β} {s : State c α β} {xs : List α} (valid : s.Valid f xs)
    (strategy : Strategy) (x : Block α) (fits : s.live + x.size ≤ c) :
    ∃ next, s.advance strategy f x = some next ∧ next.Valid f (xs ++ x.items) := by
  rw [advance, ite_eq_left fits]
  refine ⟨_, rfl, ?_, ?_, ?_⟩
  · simp [valid.1]
  · simp only [valid.1]
    exact valid.2.1.append x.values (by simpa [valid.1] using fits)
  · cases strategy with
    | rebuild =>
      simp only [valid.1]
      exact (valid.2.1.append x.values (by simpa [valid.1] using fits)).map f
    | incremental =>
      have hv := valid.2.2.append (f ∘ x.values) (by simpa [valid.1] using fits)
      simpa [valid.1, Block.items, List.map_ofFn] using hv

def run (strategy : Strategy) (f : α → β) (s : State c α β) :
    List (Block α) → Option (State c α β)
  | [] => some s
  | x :: rest => (s.advance strategy f x).bind fun next => next.run strategy f rest

/-- Every finite sequence of blocks, including prefill and one-token
    decoding, implements the same logical concatenation in both strategies. -/
theorem Valid.trace {f : α → β} {s : State c α β} {xs : List α} (valid : s.Valid f xs)
    (strategy : Strategy) (blocks : List (Block α))
    (fits : s.live + (blocks.map Block.items).flatten.length ≤ c) :
    ∃ next, s.run strategy f blocks = some next ∧
      next.Valid f (xs ++ (blocks.map Block.items).flatten) := by
  induction blocks generalizing s xs with
  | nil => exact ⟨s, rfl, by simpa using valid⟩
  | cons x rest ih =>
    simp only [List.map_cons, List.flatten_cons, List.length_append, Block.length] at fits
    obtain ⟨next, step, ok⟩ := valid.step strategy x (by omega)
    have hn := ok.1
    simp only [List.length_append, Block.length] at hn
    have := valid.1
    obtain ⟨last, hr, hl⟩ := ih ok (by omega)
    exact ⟨last, by simp [run, step, hr], by simpa using hl⟩

end State
end StableHLO.KVCache
