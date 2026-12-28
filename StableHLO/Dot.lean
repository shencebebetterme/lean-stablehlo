import StableHLO.Check

/-!
# Ordered inputs of a StableHLO dot_general

The specification transposes each operand into [batch, free, contracting]
order. Fixing the output then gives a pair of values for each contracting
index. We prove equality *before* any multiplication, rounding or accumulation.
The result theorem is parametric in a common evaluator and makes no algebraic
assumptions about floating-point arithmetic or any reduction schedule.
-/
namespace StableHLO

namespace Index
variable {s t : Shape}

def join {s : Shape} : Index s → Index t → Index (s ++ t) :=
  match s with
  | [] => fun _ j => j
  | _ :: _ => fun i j => cons (head i) (join (tail i) j)

def split (s t : Shape) : Index (s ++ t) → Index s × Index t :=
  match s with
  | [] => fun j => (scalar, j)
  | _ :: s => fun j =>
    let (u, v) := split s t (tail j)
    (cons (head j) u, v)

@[simp] theorem join_split (j : Index (s ++ t)) :
    (split s t j).1.join (split s t j).2 = j := by
  induction s with
  | nil => rfl
  | cons d s ih =>
    simp only [split, join, head_cons, tail_cons, ih, cons_head_tail]

@[simp] theorem split_join (i : Index s) (j : Index t) :
    split s t (i.join j) = (i, j) := by
  induction s with
  | nil =>
    have h : scalar = i := by funext d; exact Fin.elim0 d
    exact congrArg (fun k => (k, j)) h
  | cons d s ih =>
    simp only [join, split, head_cons, tail_cons, ih, cons_head_tail]

theorem coords_join (i : Index s) (j : Index t) :
    (i.join j).coords = i.coords ++ j.coords := by
  induction s with
  | nil => simp [coords, join]
  | cons d s ih =>
    have hc {d : Nat} {s : Shape} (i : Index (d :: s)) :
        i.coords = (head i).val :: (tail i).coords := List.ofFn_succ
    rw [hc, hc i, join, head_cons, tail_cons, ih, List.cons_append]

end Index

namespace Dot

/-- Axis blocks in the order prescribed by dot_general. -/
structure Geometry where
  batch : Shape
  lhsFree : Shape
  rhsFree : Shape
  contracting : Shape
  deriving DecidableEq

def Geometry.lhs (g : Geometry) := (g.batch ++ g.lhsFree) ++ g.contracting
def Geometry.rhs (g : Geometry) := (g.batch ++ g.rhsFree) ++ g.contracting
def Geometry.output (g : Geometry) := (g.batch ++ g.lhsFree) ++ g.rhsFree

variable {s t s' t' : Shape} {g : Geometry} {α β γ : Type}

/-- Paths include any explicit operand layouts followed by the implicit
canonical permutations from the dimension numbers of dot_general. -/
structure Program (s t : Shape) (g : Geometry) where
  lhs : Path s g.lhs
  rhs : Path t g.rhs

/-- The indexed argument to multiplication. It retains both operand roles
and all contracting axes in their original order. -/
def argument (p : Program s t g) (x : Tensor s α) (y : Tensor t β)
    (out : Index g.output) (k : Index g.contracting) : α × β :=
  let (bl, r) := Index.split (g.batch ++ g.lhsFree) g.rhsFree out
  let (b, _) := Index.split g.batch g.lhsFree bl
  (p.lhs.run x (bl.join k), p.rhs.run y ((b.join r).join k))

theorem argument_at (p : Program s t g) (x : Tensor s α) (y : Tensor t β)
    (b : Index g.batch) (l : Index g.lhsFree) (r : Index g.rhsFree) (k : Index g.contracting) :
    argument p x y ((b.join l).join r) k =
      (p.lhs.run x ((b.join l).join k), p.rhs.run y ((b.join r).join k)) := by
  simp [argument]

/-- A fixed evaluator may depend on the output index and on every operand
pair in the contraction. It could implement any one fixed accumulation tree. -/
abbrev Evaluator (g : Geometry) (α β γ : Type) :=
  Index g.output → (Index g.contracting → α × β) → γ

def evaluate (p : Program s t g) (reduce : Evaluator g α β γ)
    (x : Tensor s α) (y : Tensor t β) : Tensor g.output γ :=
  fun out => reduce out (argument p x y out)

/-- Equality of the ordered input pairs implies equality under every common
evaluator. This does not identify evaluators with different rounding schedules. -/
theorem evaluate_congr (p q : Program s t g) (reduce : Evaluator g α β γ)
    (x : Tensor s α) (y : Tensor t β) (h : argument p x y = argument q x y) :
    evaluate p reduce x y = evaluate q reduce x y := by
  funext out
  simp only [evaluate, h]

/-- Compose a transposition of the right operand with the dot's own
[batch, free, contracting] permutation. The left operand is unrestricted. -/
theorem absorb_rhs_transpose (left : Path s g.lhs)
    (p : Permutation t t') (q : Permutation t' g.rhs)
    (x : Tensor s α) (y : Tensor t β) :
    argument (g := g) ⟨left, .cons (.axes q.asBroadcast) (.done _)⟩ x (transpose p y) =
    argument (g := g) ⟨left, .cons (.axes (p.thenPerm q).asBroadcast) (.done _)⟩ x y := by
  funext out k
  have h : (Path.cons (.axes q.asBroadcast) (.done _)).run (transpose p y) =
      (Path.cons (.axes (p.thenPerm q).asBroadcast) (.done _)).run y :=
    transpose_transpose p q y
  simp only [argument, h]

/-- The same fusion applies to a transposed left input. -/
theorem absorb_lhs_transpose (right : Path t g.rhs)
    (p : Permutation s s') (q : Permutation s' g.lhs)
    (x : Tensor s α) (y : Tensor t β) :
    argument (g := g) ⟨.cons (.axes q.asBroadcast) (.done _), right⟩ (transpose p x) y =
    argument (g := g) ⟨.cons (.axes (p.thenPerm q).asBroadcast) (.done _), right⟩ x y := by
  funext out k
  have h : (Path.cons (.axes q.asBroadcast) (.done _)).run (transpose p x) =
      (Path.cons (.axes (p.thenPerm q).asBroadcast) (.done _)).run x :=
    transpose_transpose p q x
  simp only [argument, h]

theorem check_argument (p q : Program s t g) (limit : Nat) (ml mr : Method)
    (hl : p.lhs.check q.lhs limit = .equivalent ml)
    (hr : p.rhs.check q.rhs limit = .equivalent mr)
    (x : Tensor s α) (y : Tensor t β) : argument p x y = argument q x y := by
  funext out k
  simp only [argument, p.lhs.check_equivalent q.lhs limit ml hl x,
    p.rhs.check_equivalent q.rhs limit mr hr y]

end Dot
end StableHLO
