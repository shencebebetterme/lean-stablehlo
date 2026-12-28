import StableHLO.GQADot

/-!
# Rewrites inside grouped attention

A transpose on the last two axes commutes with the row-major expansion
of KV heads. Every consumer sees the same tensor. A separate adapter
handles the batch-one squeeze and output rotation emitted by JAX matmul.
-/

namespace StableHLO.GQA
open Index
variable {b h g m n d : Nat} {α β : Type}

def at4 (a : Fin b) (k : Fin h) (i : Fin m) (j : Fin n) : Index [b,h,m,n] :=
  cons a (cons k (cons i (cons j scalar)))

theorem all4 (i : Index [b,h,m,n]) :
    ∃ a k t s, i = at4 a k t s := by
  refine ⟨head i, head (tail i), head (tail (tail i)), head (tail (tail (tail i))), ?_⟩
  have empty : scalar = tail (tail (tail (tail i))) := by funext z; exact Fin.elim0 z
  simp only [at4, empty, cons_head_tail]

/-- The source and candidate flatten different rank-five tensors when
    the candidate transposes the wrong head grouping. -/
def replicate (layout : Route) (g : Nat) (x : Tensor [b,h,m,n] α) :
    Tensor [b,h*g,m,n] α :=
  match layout with
  | .grouped => reshape (shape b h g [m,n]) (duplicate x g)
  | .tiled => fun i =>
    let q := head (tail i)
    reshape (shape b g h [m,n]) (tile x g)
      (cons (head i) (cons (q.cast (Nat.mul_comm h g)) (tail (tail i))))

theorem replicate_at (layout : Route) (x : Tensor [b,h,m,n] α)
    (a : Fin b) (q : Fin (h*g)) (t : Fin m) (s : Fin n) :
    replicate layout g x (at4 a q t s) = x (at4 a (layout.split q).1 t s) := by
  cases layout <;> simp only [replicate, at4, head_cons, tail_cons, reshape, reshape_head] <;> rfl

private def swapEnd : Fin 4 → Fin 4
  | 0 => 0
  | 1 => 1
  | 2 => 3
  | 3 => 2

def exchange (b h m n : Nat) : Permutation [b,h,m,n] [b,h,n,m] where
  perm := swapEnd
  inv := swapEnd
  left := by change ∀ i : Fin 4, swapEnd (swapEnd i) = i; decide +kernel
  right := by change ∀ i : Fin 4, swapEnd (swapEnd i) = i; decide +kernel
  dims := by
    intro i
    match (show Fin 4 from i) with
    | 0 | 1 | 2 | 3 => rfl

theorem exchange_at (x : Tensor [b,h,m,n] α) (a : Fin b) (q : Fin h) (i : Fin n) (j : Fin m) :
    transpose (exchange b h m n) x (at4 a q i j) = x (at4 a q j i) := by
  apply congrArg x
  funext axis
  apply Fin.ext
  rw [Permutation.pull_inv]
  match (show Fin 4 from axis) with
  | 0 | 1 | 2 | 3 => rfl

structure HoistRequest where
  batch : Nat
  heads : Nat
  groups : Nat
  rows : Nat
  cols : Nat
  layout : Route

namespace HoistRequest

abbrev Input (r : HoistRequest) (α : Type) := Tensor [r.batch,r.heads,r.rows,r.cols] α
abbrev Output (r : HoistRequest) (α : Type) :=
  Tensor [r.batch,r.heads*r.groups,r.cols,r.rows] α

def before (r : HoistRequest) (x : r.Input α) : r.Output α :=
  transpose (exchange r.batch (r.heads*r.groups) r.rows r.cols) (replicate .grouped r.groups x)

def after (r : HoistRequest) (x : r.Input α) : r.Output α :=
  replicate r.layout r.groups (transpose (exchange r.batch r.heads r.rows r.cols) x)

def Formed (r : HoistRequest) : Prop :=
  0 < r.batch ∧ 0 < r.heads ∧ 0 < r.groups ∧ 0 < r.rows ∧ 0 < r.cols

instance (r : HoistRequest) : Decidable r.Formed := by unfold Formed; infer_instance

def Correct (r : HoistRequest) : Prop :=
  r.Formed ∧ ∀ (α : Type) (x : r.Input α), r.before x = r.after x

theorem correct (r : HoistRequest) (ok : r.Formed ∧ r.layout.Compatible r.heads r.groups) :
    r.Correct := by
  refine ⟨ok.1, ?_⟩
  intro α x
  funext idx
  obtain ⟨a, q, i, j, rfl⟩ := all4 idx
  rw [before, exchange_at, replicate_at, after, replicate_at, exchange_at, Route.head_eq r.layout ok.2]
  rfl

theorem Correct.in_context {r : HoistRequest} (ok : r.Correct)
    (x : r.Input α) (downstream : r.Output α → β) :
    downstream (r.before x) = downstream (r.after x) := congrArg downstream (ok.2 α x)

def Different (r : HoistRequest) : Prop :=
  ∃ (x : r.Input Bool) (a : Fin r.batch) (q : Fin (r.heads*r.groups)) (i : Fin r.cols)
    (j : Fin r.rows), q.val = 1 ∧
    r.before x (at4 a q i j) = true ∧ r.after x (at4 a q i j) = false

theorem different (r : HoistRequest)
    (bad : r.Formed ∧ ¬r.layout.Compatible r.heads r.groups) : r.Different := by
  obtain ⟨⟨hb, hh, hg, hm, hn⟩, bad⟩ := bad
  unfold Route.Compatible at bad
  have wrong : r.layout = .tiled := by
    cases h : r.layout with
    | grouped => exact False.elim (bad (.inl h))
    | tiled => rfl
  have h : 1 < r.heads := by omega
  have g : 1 < r.groups := by omega
  let q : Fin (r.heads * r.groups) := ⟨1, Route.one_lt h g⟩
  let x : r.Input Bool := fun i => decide ((head (tail i)).val = 0)
  refine ⟨x, ⟨0, hb⟩, q, ⟨0, hn⟩, ⟨0, hm⟩, rfl, ?_⟩
  rw [before, exchange_at, replicate_at, after, replicate_at, exchange_at, wrong]
  have a : ((Route.grouped.split q).1).val = 0 := (Route.wrong_at_one h g).1
  have b : ((Route.tiled.split q).1).val = 1 := (Route.wrong_at_one h g).2
  simp [x, at4, a, b]

theorem Different.refutes {r : HoistRequest} (bad : r.Different) : ¬r.Correct := by
  obtain ⟨x, a, q, i, j, _, left, right⟩ := bad
  intro ok
  rw [ok.2 Bool x, right] at left
  contradiction

theorem correct_iff (r : HoistRequest) :
    r.Correct ↔ r.Formed ∧ r.layout.Compatible r.heads r.groups := by
  refine ⟨fun ok => ⟨ok.1, ?_⟩, r.correct⟩
  exact Classical.byContradiction fun bad => (r.different ⟨ok.1, bad⟩).refutes ok

theorem transpose_volume (r : HoistRequest) :
    [r.batch,r.heads*r.groups,r.rows,r.cols].prod =
      r.groups * [r.batch,r.heads,r.rows,r.cols].prod := by
  simp only [List.prod_cons]
  ac_rfl

end HoistRequest
namespace Singleton

/- JAX matmul with B=1 can first drop the unit batch on the left.
   The dot then batches over heads only and keeps the RHS batch as
   a free axis. Transpose [2,0,1,3] restores the batch at the end. -/

private def perm : Fin 4 → Fin 4
  | 0 => 2
  | 1 => 0
  | 2 => 1
  | 3 => 3

private def inv : Fin 4 → Fin 4
  | 0 => 1
  | 1 => 2
  | 2 => 0
  | 3 => 3

def restore (h m n : Nat) : Permutation [h,m,1,n] [1,h,m,n] where
  perm := perm
  inv := inv
  left := by change ∀ i : Fin 4, perm (inv i) = i; decide +kernel
  right := by change ∀ i : Fin 4, inv (perm i) = i; decide +kernel
  dims := by
    intro i
    match (show Fin 4 from i) with
    | 0 | 1 | 2 | 3 => rfl

theorem restore_at (q : Fin h) (i : Fin m) (j : Fin n) :
    (restore h m n).pull (at4 0 q i j) = at4 q i 0 j := by
  funext axis
  apply Fin.ext
  rw [Permutation.pull_inv]
  match (show Fin 4 from axis) with
  | 0 | 1 | 2 | 3 => rfl

def matrix (x : Matrix b h m n α) : Tensor [b,h,m,n] α := fun i =>
  x (head i) (head (tail i)) (head (tail (tail i))) (head (tail (tail (tail i))))

def squeeze (x : Matrix 1 h m d α) : Tensor [h,m,d] α :=
  reshape (by simp) (matrix x)

theorem squeeze_at (x : Matrix 1 h m d α) (q : Fin h) (i : Fin m) (k : Fin d) :
    squeeze x (cons q (cons i (cons k scalar))) = x 0 q i k := by
  have h :
      Index.reshape (s := [1,h,m,d]) (t := [h,m,d]) (by simp) (cons q (cons i (cons k scalar))) =
        at4 0 q i k := by
    apply (Index.encode_injective _ _).mp
    apply Fin.ext
    rw [Index.reshape_position]
    simp [Index.encode, at4]
  rw [squeeze, reshape, h]
  rfl

def geometry (h m n d : Nat) : Dot.Geometry := ⟨[h],[m],[1,n],[d]⟩

/-- Reorder the repeated RHS to [head, unit batch, column, depth]. -/
def rhs (g : Nat) (y : Matrix 1 h d n β) : Tensor [h*g,1,n,d] β := fun i =>
  replicate .grouped g (matrix y)
    (at4 (head (tail i)) (head i) (head (tail (tail (tail i)))) (head (tail (tail i))))

def argument (x : Matrix 1 (h*g) m d α) (y : Matrix 1 h d n β)
    (q : Fin (h*g)) (row : Fin m) (col : Fin n) (k : Fin d) : α × β :=
  let p : Dot.Program [h*g,m,d] [h*g,1,n,d] (geometry (h*g) m n d) := ⟨.done _, .done _⟩
  Dot.argument p (squeeze x) (rhs g y) ((restore (h*g) m n).pull (at4 0 q row col)) (cons k scalar)

theorem argument_eq (x : Matrix 1 (h*g) m d α) (y : Matrix 1 h d n β)
    (q : Fin (h*g)) (row : Fin m) (col : Fin n) (k : Fin d) :
    argument x y q row col k = repeated x y 0 q row col k := by
  unfold argument
  rw [restore_at]
  change (squeeze x (cons q (cons row (cons k scalar))),
      replicate .grouped g (matrix y) (at4 0 q k col)) = _
  rw [squeeze_at, replicate_at]
  rfl

end Singleton

namespace DotRequest

def SingleInputs (r : DotRequest) : Prop :=
  r.batch = 1 ∧ r.Formed ∧
  ∀ (α β : Type) (x : Matrix 1 (r.heads * r.groups) r.rows r.depth α)
    (y : Matrix 1 r.heads r.depth r.cols β) q row col k,
    Singleton.argument x y q row col k = grouped r.layout x y 0 q row col k

theorem single_iff (r : DotRequest) :
    r.SingleInputs ↔ r.batch = 1 ∧ r.SameInputs := by
  rcases r with ⟨b,h,g,m,d,n,layout⟩
  constructor
  · rintro ⟨one, ok, same⟩
    change b = 1 at one
    subst b
    refine ⟨rfl, ok, ?_⟩
    intro α β x y
    funext a q row col k
    have z : a = 0 := by apply Fin.ext; exact Nat.eq_zero_of_le_zero (Nat.le_of_lt_succ a.isLt)
    rw [z, ← Singleton.argument_eq]
    exact same α β x y q row col k
  · rintro ⟨one, ok, same⟩
    change b = 1 at one
    subst b
    refine ⟨rfl, ok, ?_⟩
    intro α β x y q row col k
    rw [Singleton.argument_eq, same α β x y]

theorem single_inputs (r : DotRequest)
    (ok : r.batch = 1 ∧ r.Formed ∧ r.layout.Compatible r.heads r.groups) : r.SingleInputs :=
  r.single_iff.mpr ⟨ok.1, r.same_inputs ok.2⟩

theorem Mismatch.refutes_single {r : DotRequest} (bad : r.Mismatch) : ¬r.SingleInputs :=
  fun h => bad.refutes (r.single_iff.mp h).2

end DotRequest
end StableHLO.GQA
