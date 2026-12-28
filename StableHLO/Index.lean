import Std

/-!
# Static, ranked tensor indices

The final axis varies fastest in the StableHLO specification's lexicographic
order. This module constructs that order's rank and inverse, including rank
zero and empty index spaces. No indexing function needs a default element.
-/

namespace StableHLO

abbrev Shape := List Nat
abbrev Axis (s : Shape) := Fin s.length
abbrev Index (s : Shape) := (d : Axis s) → Fin (s.get d)
abbrev Tensor (s : Shape) (α : Type) := Index s → α

namespace Index
variable {s t u : Shape} {d : Nat}

/-- The empty tuple indexes the unique element of a scalar. -/
def scalar : Index [] := fun i => Fin.elim0 i

def cons (x : Fin d) (xs : Index s) : Index (d :: s) :=
  fun i => Fin.cases (motive := fun j => Fin ((d :: s).get j)) x xs i

def head (i : Index (d :: s)) : Fin d := i 0

def tail (i : Index (d :: s)) : Index s := fun j => i j.succ

@[simp] theorem head_cons (x : Fin d) (xs : Index s) : head (cons x xs) = x := rfl

@[simp] theorem tail_cons (x : Fin d) (xs : Index s) : tail (cons x xs) = xs := by
  funext j
  rfl

@[simp] theorem cons_head_tail (i : Index (d :: s)) : cons (head i) (tail i) = i := by
  funext j
  refine Fin.cases ?_ (fun k => ?_) j
  · rfl
  · exact Fin.cases_succ k

private theorem offset_lt {x n y m : Nat} (hx : x < n) (hy : y < m) :
    x * m + y < n * m := by
  have h := Nat.mul_le_mul_right m hx
  rw [Nat.succ_mul] at h
  omega

/-- Zero-based row-major position. Each tail occupies a contiguous block. -/
def encode : {s : Shape} → Index s → Fin s.prod
  | [], _ => ⟨0, by simp⟩
  | _ :: s, i =>
    let r := encode (tail i)
    ⟨(head i).val * s.prod + r.val, by
      rw [List.prod_cons]
      exact offset_lt (head i).isLt r.isLt⟩

/-- Mixed-radix unranking. A valid flat position guarantees a nonzero divisor. -/
def decode : (s : Shape) → Fin s.prod → Index s
  | [], _ => scalar
  | d :: s, p =>
    have hp : p.val < d * s.prod := by simpa using p.isLt
    have h : 0 < s.prod := Nat.pos_of_ne_zero (by
      intro he
      simp [he] at hp)
    cons ⟨p.val / s.prod, (Nat.div_lt_iff_lt_mul h).mpr hp⟩
      (decode s ⟨p.val % s.prod, Nat.mod_lt _ h⟩)

@[simp] theorem decode_encode (i : Index s) : decode s (encode i) = i := by
  induction s with
  | nil =>
    funext j
    exact Fin.elim0 j
  | cons d s ih =>
    have h := (encode (tail i)).isLt
    have hp : 0 < s.prod := by omega
    rw [decode, encode]
    dsimp only
    refine Eq.trans ?_ ((congrArg (cons (head i)) (ih (tail i))).trans (cons_head_tail i))
    congr 1
    · apply Fin.ext
      dsimp only
      rw [Nat.mul_comm (head i).val, Nat.mul_add_div hp, Nat.div_eq_of_lt h, Nat.add_zero]
    · apply congrArg (decode s)
      apply Fin.ext
      dsimp only
      rw [Nat.mul_comm (head i).val, Nat.mul_add_mod, Nat.mod_eq_of_lt h]

@[simp] theorem encode_decode (p : Fin s.prod) : encode (decode s p) = p := by
  induction s with
  | nil =>
    apply Fin.ext
    have h : p.val < 1 := by simpa using p.isLt
    change 0 = p.val
    omega
  | cons d s ih =>
    rw [decode, encode]
    simp only [head_cons, tail_cons, ih]
    apply Fin.ext
    exact (Nat.add_comm _ _).trans ((congrArg (p.val % s.prod + ·)
      (Nat.mul_comm _ _)).trans (Nat.mod_add_div _ _))

theorem encode_injective (i j : Index s) : encode i = encode j ↔ i = j := by
  constructor
  · intro h
    simpa using congrArg (decode s) h
  · exact congrArg encode

/-- Compare the first unequal coordinate, independently of flat positions. -/
def Lex : {s : Shape} → Index s → Index s → Prop
  | [], _, _ => False
  | _ :: _, i, j => head i < head j ∨ head i = head j ∧ Lex (tail i) (tail j)

private theorem block_order {a b x y m : Nat} (hx : x < m) (hy : y < m) :
    a * m + x < b * m + y ↔ a < b ∨ a = b ∧ x < y := by
  rcases Nat.lt_trichotomy a b with h | h | h
  · have := offset_lt h hx
    omega
  · subst a
    omega
  · have := offset_lt h hy
    omega

/-- The encode/decode bijection enumerates precisely the lexicographic order. -/
theorem encode_lt_iff_lex (i j : Index s) : encode i < encode j ↔ Lex i j := by
  induction s with
  | nil => simp [encode, Lex]
  | cons d s ih =>
    rw [Lex, encode, encode, Fin.lt_def]
    dsimp only
    rw [block_order (encode (tail i)).isLt (encode (tail j)).isLt,
      ← Fin.lt_def, Fin.val_inj, ← Fin.lt_def, ih]

/-- Pull an output index back through a reshape. -/
def reshape (h : s.prod = t.prod) (j : Index t) : Index s :=
  decode s ((encode j).cast h.symm)

theorem reshape_position (h : s.prod = t.prod) (j : Index t) :
    (encode (reshape h j)).val = (encode j).val := by
  simp [reshape]

@[simp] theorem reshape_id (j : Index s) : reshape (s := s) (t := s) rfl j = j := by
  simp [reshape]

theorem reshape_comp (h : s.prod = t.prod) (k : t.prod = u.prod) (j : Index u) :
    reshape h (reshape k j) = reshape (h.trans k) j := by
  apply (encode_injective _ _).mp
  apply Fin.ext
  rw [reshape_position, reshape_position, reshape_position]

def coords (i : Index s) : List Nat := List.ofFn fun d => (i d).val

end Index

def reshape {s t : Shape} {α : Type} (h : s.prod = t.prod) (x : Tensor s α) : Tensor t α :=
  fun i => x (Index.reshape h i)

theorem reshape_reshape {s t u : Shape} {α : Type}
    (h : s.prod = t.prod) (k : t.prod = u.prod) (x : Tensor s α) :
    reshape k (reshape h x) = reshape (h.trans k) x := by
  funext i
  exact congrArg x (Index.reshape_comp h k i)

end StableHLO
