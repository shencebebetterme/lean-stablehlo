import StableHLO.KVCache

/-!
# Grouped-query attention head indices

StableHLO reshape preserves row-major order. Flattening [KV, group]
associates a query with quotient q / group. Inserting the broadcast axis
before KV instead gives [group, KV] and routes q to the remainder q % KV.
Both programs have the same output shape.
-/

namespace StableHLO.GQA
open KVCache
variable {b h g m n d : Nat} {α : Type}

private theorem inner_pos (q : Fin (h * g)) : 0 < g := by
  have := q.isLt
  by_cases h : g = 0
  · simp [h] at this
  · omega

def outer (q : Fin (h * g)) : Fin h :=
  ⟨q.val / g, (Nat.div_lt_iff_lt_mul (inner_pos q)).mpr q.isLt⟩

def inner (q : Fin (h * g)) : Fin g :=
  ⟨q.val % g, Nat.mod_lt _ (inner_pos q)⟩

def flatten (a : Fin h) (i : Fin g) : Fin (h * g) :=
  ⟨a.val * g + i.val, by
    have := Nat.mul_le_mul_right g a.isLt
    rw [Nat.succ_mul] at this
    omega⟩

theorem flatten_split (q : Fin (h * g)) : flatten (outer q) (inner q) = q := by
  exact Fin.ext (Nat.div_add_mod' q.val g)

theorem split_flatten (a : Fin h) (i : Fin g) :
    outer (flatten a i) = a ∧ inner (flatten a i) = i := by
  have hg : 0 < g := Nat.zero_lt_of_lt i.isLt
  constructor <;> apply Fin.ext
  · simp only [outer, flatten, Nat.mul_comm a.val, Nat.mul_add_div hg,
      Nat.div_eq_of_lt i.isLt, Nat.add_zero]
  · simp only [inner, flatten, Nat.mul_comm a.val, Nat.mul_add_mod, Nat.mod_eq_of_lt i.isLt]

theorem shape (b h g : Nat) (s : Shape) :
    (b :: h :: g :: s).prod = (b :: h * g :: s).prod := by simp [Nat.mul_assoc]

/-- Splitting a head uses precisely the library's ranked reshape semantics,
    for arbitrary trailing axes and arbitrary batch size. -/
theorem reshape_head {s : Shape} (batch : Fin b) (q : Fin (h * g)) (rest : Index s) :
    Index.reshape (shape b h g s) (Index.cons batch (Index.cons q rest)) =
      Index.cons batch (Index.cons (outer q) (Index.cons (inner q) rest)) := by
  apply (Index.encode_injective _ _).mp
  apply Fin.ext
  rw [Index.reshape_position]
  have hq : q.val = (outer q).val * g + (inner q).val := (Nat.div_add_mod' q.val g).symm
  simp only [Index.encode, Index.head_cons, Index.tail_cons, List.prod_cons]
  rw [hq]
  simp only [Nat.add_mul, Nat.mul_assoc, Nat.add_assoc]

inductive Route where
  | grouped
  | tiled
  deriving DecidableEq

namespace Route

def split (layout : Route) (q : Fin (h * g)) : Fin h × Fin g :=
  match layout with
  | .grouped => (outer q, inner q)
  | .tiled =>
    let t := q.cast (Nat.mul_comm h g)
    (inner t, outer t)

def join (layout : Route) (a : Fin h) (i : Fin g) : Fin (h * g) :=
  match layout with
  | .grouped => flatten a i
  | .tiled => (flatten i a).cast (Nat.mul_comm g h)

theorem join_split (layout : Route) (q : Fin (h * g)) :
    layout.join (layout.split q).1 (layout.split q).2 = q := by
  cases layout <;> simp [join, split, flatten_split]

theorem split_join (layout : Route) (a : Fin h) (i : Fin g) :
    layout.split (layout.join a i) = (a, i) := by
  cases layout <;> simp [join, split, (split_flatten a i).1, (split_flatten a i).2,
    (split_flatten i a).1, (split_flatten i a).2]

def Compatible (layout : Route) (h g : Nat) : Prop :=
  layout = .grouped ∨ h = 1 ∨ g = 1

instance (layout : Route) (h g : Nat) : Decidable (layout.Compatible h g) := by
  unfold Compatible
  infer_instance

theorem head_eq (layout : Route) (ok : layout.Compatible h g) (q : Fin (h * g)) :
    (layout.split q).1 = outer q := by
  rcases ok with rfl | rfl | rfl
  · rfl
  · apply Fin.ext
    omega
  · cases layout
    · rfl
    · have lt : q.val < h := by simpa using q.isLt
      exact Fin.ext (by simp [split, inner, outer, Nat.mod_eq_of_lt lt])

theorem one_lt (hh : 1 < h) (hg : 1 < g) : 1 < h * g := by
  have := Nat.mul_le_mul_left h (show 1 ≤ g by omega)
  rw [Nat.mul_one] at this
  omega

theorem wrong_at_one (hh : 1 < h) (hg : 1 < g) :
    let q : Fin (h * g) := ⟨1, one_lt hh hg⟩
    (outer q).val = 0 ∧ ((tiled.split q).1).val = 1 := by
  exact ⟨Nat.div_eq_of_lt hg, Nat.mod_eq_of_lt hh⟩

theorem compatible_iff (layout : Route) (hh : 0 < h) (hg : 0 < g) :
    layout.Compatible h g ↔ ∀ q : Fin (h * g), (layout.split q).1 = outer q := by
  refine ⟨layout.head_eq, ?_⟩
  intro all
  cases layout
  · exact .inl rfl
  · by_cases small : h = 1 ∨ g = 1
    · exact .inr small
    have a : 1 < h := by omega
    have b : 1 < g := by omega
    have e := congrArg Fin.val (all ⟨1, one_lt a b⟩)
    have := wrong_at_one a b
    dsimp only at this
    omega

end Route

/-- One frame for each position, in [batch, head, feature] coordinates. -/
abbrev Frame (b h d : Nat) (α : Type) := Fin b → Fin h → Fin d → α

def expand (layout : Route) (g : Nat) (x : Frame b h d α) : Frame b (h * g) d α :=
  fun batch q k => x batch (layout.split q).1 k

theorem expand_eq (layout : Route) (ok : layout.Compatible h g) :
    @expand b h d α layout g = expand .grouped g := by
  funext x batch q k
  exact congrArg (fun a => x batch a k) (layout.head_eq ok q)

def ranked (x : Tape m (Frame b h d α)) : Tensor [b, h, m, d] α := fun i =>
  x (Index.head (Index.tail (Index.tail i))) (Index.head i) (Index.head (Index.tail i))
    (Index.head (Index.tail (Index.tail (Index.tail i))))

/-- Inserting the broadcast axis after KV uses [0,1,3,4]. -/
def duplicate (x : Tensor [b, h, m, d] α) (g : Nat) : Tensor [b, h, g, m, d] α := fun i =>
  x (Index.cons (Index.head i) (Index.cons (Index.head (Index.tail i))
    (Index.tail (Index.tail (Index.tail i)))))

theorem expand_grouped (x : Tape m (Frame b h d α)) (batch : Fin b) (q : Fin (h * g))
    (rest : Index [m, d]) :
    reshape (shape b h g [m, d]) (duplicate (ranked x) g)
        (Index.cons batch (Index.cons q rest)) =
      ranked (expand .grouped g ∘ x) (Index.cons batch (Index.cons q rest)) := by
  rw [reshape, reshape_head]
  rfl

/-- Inserting the broadcast axis before KV uses [0,2,3,4]. -/
def tile (x : Tensor [b, h, m, d] α) (g : Nat) : Tensor [b, g, h, m, d] α := fun i =>
  x (Index.cons (Index.head i) (Index.tail (Index.tail i)))

theorem expand_tiled (x : Tape m (Frame b h d α)) (batch : Fin b) (q : Fin (h * g))
    (rest : Index [m, d]) :
    reshape (shape b g h [m, d]) (tile (ranked x) g)
        (Index.cons batch (Index.cons (q.cast (Nat.mul_comm h g)) rest)) =
      ranked (expand .tiled g ∘ x) (Index.cons batch (Index.cons q rest)) := by
  rw [reshape, reshape_head]
  rfl

end StableHLO.GQA
