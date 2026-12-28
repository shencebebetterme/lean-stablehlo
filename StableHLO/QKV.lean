import StableHLO.Projection
import StableHLO.Dot

/-!
# Fuse three integer projections that share an activation

For X[frame...,D] and Q,K,V of respective shapes [q,D], [k,D], [v,D],
the source contracts the last axis of X against axis 1 of each weight.
The target concatenates the weights on axis 0, contracts once, and returns
three unit-stride slices on the last result axis, preserving the full frame.
Unequal q,k,v are useful for grouped-query attention. All dimensions are
positive so an incorrect slice start has an observable one-hot witness.
-/

namespace StableHLO.QKV
open Reduction Projection

inductive Port where
  | query | key | value
  deriving DecidableEq

structure Triple where
  query : Nat
  key : Nat
  value : Nat
  deriving DecidableEq

def Triple.get (t : Triple) : Port → Nat
  | .query => t.query
  | .key => t.key
  | .value => t.value

structure Request where
  frame : Shape
  depth : Nat
  widths : Triple
  starts : Triple

namespace Request

def total (r : Request) := r.widths.query + r.widths.key + r.widths.value

def canonical (r : Request) : Triple :=
  ⟨0, r.widths.query, r.widths.query + r.widths.key⟩

def Formed (r : Request) : Prop :=
  0 < r.frame.prod ∧ 0 < r.depth ∧ r.depth ≤ 131071 ∧
  0 < r.widths.query ∧ 0 < r.widths.key ∧ 0 < r.widths.value ∧
  r.starts.query + r.widths.query ≤ r.total ∧
  r.starts.key + r.widths.key ≤ r.total ∧
  r.starts.value + r.widths.value ≤ r.total

instance (r : Request) : Decidable r.Formed := by unfold Formed; infer_instance

abbrev Activations (r : Request) := Index r.frame → Row r.depth
abbrev Weights (r : Request) := (p : Port) → Fin (r.widths.get p) → Row r.depth
abbrev Bank (r : Request) := Fin r.total → Row r.depth

/-- Physical leading-axis concatenate of three [channels, depth] weights. -/
def pack (r : Request) (w : r.Weights) : r.Bank := fun i =>
  if hq : i.val < r.widths.query then
    w .query ⟨i.val, hq⟩
  else if hk : i.val < r.widths.query + r.widths.key then
    w .key ⟨i.val - r.widths.query, by simp [Triple.get]; omega⟩
  else
    w .value ⟨i.val - (r.widths.query + r.widths.key), by
      have h := i.isLt
      unfold total at h
      simp [Triple.get]
      omega⟩

def source (r : Request) (p : Port) (j : Fin (r.widths.get p)) : Fin r.total :=
  ⟨r.canonical.get p + j.val, by
    have h := j.isLt
    cases p <;> simp [canonical, Triple.get, total] at * <;> omega⟩

/-- Full frame and unit stride are fixed by the supported grammar.
    This is the only axis that the result slices can remap. -/
def target (r : Request) (valid : r.Formed) (p : Port) (j : Fin (r.widths.get p)) :
    Fin r.total :=
  ⟨r.starts.get p + j.val, by
    have h := j.isLt
    unfold Formed at valid
    cases p <;> simp [Triple.get] at * <;> omega⟩

theorem pack_source (r : Request) (w : r.Weights) (p : Port) (j : Fin (r.widths.get p)) :
    r.pack w (r.source p j) = w p j := by
  have h := j.isLt
  cases p
  · simp only [Triple.get] at h
    simp [pack, source, canonical, Triple.get, h]
    rfl
  · simp only [Triple.get] at h
    have ge : ¬r.widths.query + j.val < r.widths.query := by omega
    simp [pack, source, canonical, Triple.get, h, ge]
    rfl
  · have ge₁ : ¬r.widths.query + r.widths.key + j.val < r.widths.query := by omega
    have ge₂ : ¬r.widths.query + r.widths.key + j.val < r.widths.query + r.widths.key := by omega
    simp [pack, source, canonical, Triple.get, ge₁, ge₂]
    rfl

def unpack (r : Request) (b : r.Bank) : r.Weights := fun p j => b (r.source p j)

theorem pack_unpack (r : Request) (b : r.Bank) : r.pack (r.unpack b) = b := by
  funext i
  unfold pack
  split
  · apply congrArg b; apply Fin.ext; simp [source, canonical, Triple.get]
  · split <;> apply congrArg b <;> apply Fin.ext <;> simp [source, canonical, Triple.get] <;> omega

/-- Compare independent i32 schedules for the original and fused dots.
    Each schedule may permute the products and insert zero seeds. -/
def Correct (r : Request) : Prop :=
  r.Formed ∧ ∀ (h : r.Formed) (x : r.Activations) (w : r.Weights)
    (i : Index r.frame) (p : Port) (j : Fin (r.widths.get p)) (s t : Schedule Int),
    s.inputs.Perm (products (x i) (w p j)) →
    t.inputs.Perm (products (x i) (r.pack w (r.target h p j))) →
    s.Exact Sum.add Sum.store32 ∧ t.Exact Sum.add Sum.store32 ∧
    s.machine Sum.add Sum.store32 = t.machine Sum.add Sum.store32

theorem correct (r : Request) (ok : r.Formed ∧ r.starts = r.canonical) : r.Correct := by
  refine ⟨ok.1, ?_⟩
  intro h x w i p j s t hs ht
  have align : r.target h p j = r.source p j := by
    apply Fin.ext
    simp [source, target, ok.2]
  rw [align, pack_source] at ht
  obtain ⟨he, hs'⟩ := scheduled _ _ h.2.2.1 s hs
  obtain ⟨hf, ht'⟩ := scheduled _ _ h.2.2.1 t ht
  exact ⟨he, hf, hs'.trans ht'.symm⟩

private theorem zeros (d : Nat) :
    Sum.add.fold (List.ofFn fun _ : Fin d => (0 : Int)) = 0 := by
  induction d with
  | zero => rfl
  | succ d ih =>
    rw [List.ofFn_succ]
    change 0 + Sum.add.fold _ = _
    rw [ih, Int.zero_add]

private theorem pulse {d : Nat} (hd : 0 < d) (w : Row d) :
    dot (fun k => if k.val = 0 then 1 else 0) w = (w ⟨0, hd⟩).toInt := by
  cases d with
  | zero => omega
  | succ d =>
    rw [dot, products, List.ofFn_succ]
    change _ + Sum.add.fold _ = _
    simp [zeros]

/-- A concrete distinction at the first output element of a given port.
    Both executions store every operation exactly. -/
def Different (r : Request) (p : Port) : Prop :=
  ∃ (h : r.Formed) (x : r.Activations) (w : r.Weights)
      (i : Index r.frame) (j : Fin (r.widths.get p)),
    (Index.encode i).val = 0 ∧ j.val = 0 ∧
    ∀ (s t : Schedule Int),
      s.inputs.Perm (products (x i) (w p j)) →
      t.inputs.Perm (products (x i) (r.pack w (r.target h p j))) →
      s.Exact Sum.add Sum.store32 ∧ t.Exact Sum.add Sum.store32 ∧
      s.machine Sum.add Sum.store32 = 1 ∧ t.machine Sum.add Sum.store32 = 0

theorem different (r : Request) (p : Port)
    (bad : r.Formed ∧ r.starts.get p ≠ r.canonical.get p) : r.Different p := by
  obtain ⟨h, ne⟩ := bad
  have positive : 0 < r.widths.get p := by
    unfold Formed at h
    cases p <;> simp [Triple.get] <;> omega
  let i := Index.decode r.frame ⟨0, h.1⟩
  let j : Fin (r.widths.get p) := ⟨0, positive⟩
  let x : r.Activations := fun a k => if (Index.encode a).val = 0 ∧ k.val = 0 then 1 else 0
  let b : r.Bank := fun a k => if a = r.source p j ∧ k.val = 0 then 1 else 0
  have hi : (Index.encode i).val = 0 := by simp [i]
  have gap : r.target h p j ≠ r.source p j := by
    intro he
    exact ne (by simpa [source, target, j] using congrArg Fin.val he)
  refine ⟨h, x, r.unpack b, i, j, hi, rfl, ?_⟩
  intro s t hs ht
  obtain ⟨es, hs'⟩ := scheduled _ _ h.2.2.1 s hs
  obtain ⟨et, ht'⟩ := scheduled _ _ h.2.2.1 t ht
  refine ⟨es, et, ?_⟩
  rw [hs', ht', pack_unpack]
  simp only [x, hi, true_and, pulse h.2.1, unpack]
  simp [b, gap]

theorem Different.refutes {r : Request} {p : Port} (bad : r.Different p) : ¬r.Correct := by
  obtain ⟨h, x, w, i, j, _, _, bad⟩ := bad
  intro good
  let s := Schedule.ordered (products (x i) (w p j))
  let t := Schedule.ordered (products (x i) (r.pack w (r.target h p j)))
  have hs : s.inputs.Perm (products (x i) (w p j)) := by simp [s]
  have ht : t.inputs.Perm (products (x i) (r.pack w (r.target h p j))) := by simp [t]
  obtain ⟨_, _, h1, h0⟩ := bad s t hs ht
  have e := (good.2 h x w i p j s t hs ht).2.2
  omega

/-- Exact decision boundary, including mismatches between equal-width ports. -/
theorem correct_iff (r : Request) : r.Correct ↔ r.Formed ∧ r.starts = r.canonical := by
  refine ⟨fun ok => ⟨ok.1, ?_⟩, r.correct⟩
  have same (p : Port) : r.starts.get p = r.canonical.get p :=
    Classical.byContradiction fun h => (r.different p ⟨ok.1, h⟩).refutes ok
  have q := same .query
  have k := same .key
  have v := same .value
  simp only [Triple.get] at q k v
  change Triple.mk r.starts.query r.starts.key r.starts.value = r.canonical
  rw [q, k, v]


/-- The row-based view agrees with the library's ranked tensors. -/
def matrix {n d : Nat} (m : Fin n → Row d) : Tensor [n, d] Int8 :=
  fun i => m (Index.head i) (Index.head (Index.tail i))

def shard {n d : Nat} (m : Fin n → Row d) : Shard [d] Int8 := ⟨n, matrix m⟩

theorem pack_concat (r : Request) (w : r.Weights) (i : Fin r.total) (k : Fin r.depth) :
    (((shard (w .query)).append (shard (w .key))).append (shard (w .value))).values
      (Index.cons i (Index.cons k Index.scalar)) = r.pack w i k := by
  change Fin (r.widths.query + r.widths.key + r.widths.value) at i
  simp only [shard, Shard.append, matrix, Index.head_cons, Index.tail_cons, pack, Triple.get]
  by_cases hq : i.val < r.widths.query
  · have hk : i.val < r.widths.query + r.widths.key := by omega
    simp [hq, hk]
  · by_cases hk : i.val < r.widths.query + r.widths.key <;> simp [hq, hk]

def geometry (frame : Shape) (d n : Nat) : Dot.Geometry := ⟨[], frame, [n], [d]⟩

def program (frame : Shape) (d n : Nat) :
    Dot.Program (frame ++ [d]) [n, d] (geometry frame d n) := ⟨.done _, .done _⟩

theorem argument {frame : Shape} {d n : Nat} (x : Tensor (frame ++ [d]) Int8)
    (w : Fin n → Row d) (i : Index frame) (j : Fin n) (k : Fin d) :
    Dot.argument (program frame d n) x (matrix w) (i.join (Index.cons j Index.scalar))
      (Index.cons k Index.scalar) = (x (i.join (Index.cons k Index.scalar)), w j k) := by
  exact Dot.argument_at (program frame d n) x (matrix w) Index.scalar i
    (Index.cons j Index.scalar) (Index.cons k Index.scalar)

/-- Match the operand pair at each contraction coordinate before multiplication. -/
theorem fused_argument (r : Request) (valid : r.Formed) (same : r.starts = r.canonical)
    (x : Tensor (r.frame ++ [r.depth]) Int8) (w : r.Weights) (i : Index r.frame)
    (p : Port) (j : Fin (r.widths.get p)) (k : Fin r.depth) :
    Dot.argument (program r.frame r.depth (r.widths.get p)) x (matrix (w p))
      (i.join (Index.cons j Index.scalar)) (Index.cons k Index.scalar) =
    Dot.argument (program r.frame r.depth r.total) x (matrix (r.pack w))
      (i.join (Index.cons (r.target valid p j) Index.scalar)) (Index.cons k Index.scalar) := by
  have align : r.target valid p j = r.source p j := by
    apply Fin.ext
    simp [source, target, same]
  rw [argument, argument, align, pack_source]

/-- Optional bridge to unsigned MatMulInteger activations. Each output
    channel receives its own column-sum correction after the slice. -/
def CorrectAffine (r : Request) : Prop :=
  r.Correct ∧ ∀ (h : r.Formed) (u : Index r.frame → Fin r.depth → UInt8)
    (z : UInt8) (w : r.Weights) (i : Index r.frame) (p : Port)
    (j : Fin (r.widths.get p)) (t c : Schedule Int),
    t.inputs.Perm (products (signed ∘ u i) (r.pack w (r.target h p j))) →
    c.inputs.Perm (List.ofFn fun k => (w p j k).toInt) →
    t.Exact Sum.add Sum.store32 ∧ c.Exact Sum.add Sum.store32 ∧
    Sum.store32 ((128 - (z.toNat : Int)) * c.machine Sum.add Sum.store32) =
      correction z (w p j) ∧
    Sum.store32 (t.machine Sum.add Sum.store32 + Sum.store32
      ((128 - (z.toNat : Int)) * c.machine Sum.add Sum.store32)) = affine (u i) z (w p j)

theorem correct_affine (r : Request)
    (ok : r.Formed ∧ r.starts = r.canonical ∧ r.depth ≤ 65535) : r.CorrectAffine := by
  refine ⟨r.correct ⟨ok.1, ok.2.1⟩, ?_⟩
  intro h u z w i p j t c ht hc
  have align : r.target h p j = r.source p j := by
    apply Fin.ext
    simp [source, target, ok.2.1]
  rw [align, pack_source] at ht
  exact affine_exact _ _ _ ok.2.2 _ _ ht hc

end Request
end StableHLO.QKV
