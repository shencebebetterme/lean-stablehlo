import StableHLO.KVCache

/-!
# A dynamic write followed by a dynamic read

The source uses JAX's signed starts. The deployment transposes the operands,
executes in column/row order, then transposes *both* outputs back. It may
specialize each of the four sign tests independently. We check a Cartesian
product of signed intervals without enumerating its points.
-/

namespace StableHLO.Window

/-- The deployment either retains the signed correction or omits it on this axis. -/
structure Axis where
  lo : Int
  hi : Int
  wrap : Bool

abbrev Axis.Admits (a : Axis) (i : Int) : Prop := a.lo ≤ i ∧ i ≤ a.hi

/-- The sign correction happens once, before StableHLO's own clamping. -/
def signed (n : Nat) (i : Int) : Int := if i < 0 then i + n else i

def start (n width : Nat) (i : Int) : Nat :=
  KVCache.adjusted n width (signed n i)

def Axis.lowered (a : Axis) (n width : Nat) (i : Int) : Nat :=
  KVCache.adjusted n width (max 0 (if a.wrap then signed n i else i))

theorem start_fits {n width : Nat} (i : Int) (h : width ≤ n) :
    start n width i + width ≤ n := by
  unfold start KVCache.adjusted
  omega

/-- Only the selected sum matters. In the negative arm it fits in signed i32. -/
theorem signed_fits {n : Nat} {i : Int} (size : n < 2^31)
    (input : -(2^31) ≤ i ∧ i < 2^31) :
    -(2^31) ≤ signed n i ∧ signed n i < 2^31 := by
  unfold signed
  split <;> omega

def Axis.guard (a : Axis) (n width : Nat) : Bool :=
  a.wrap || decide (n ≤ width ∨ a.hi ≤ -(n : Int) ∨ 0 ≤ a.lo)

/-- A missing sign correction matters precisely on [-n+1, -1] for a
proper subwindow. Endpoints alone can both agree while the interior fails. -/
theorem Axis.guard_iff (a : Axis) (n width : Nat) (pos : 0 < width) (range : a.lo ≤ a.hi) :
    a.guard n width = true ↔
      ∀ i, a.Admits i → start n width i = a.lowered n width i := by
  have floor (i : Int) : (max 0 i).toNat = i.toNat := by omega
  constructor
  · intro h i hi
    simp only [guard, Bool.or_eq_true, decide_eq_true_eq] at h
    unfold Admits at hi
    simp only [start, lowered, signed, KVCache.adjusted, floor]
    split <;> split <;> try rfl
    rcases h with h | h | h | h
    · contradiction
    · simp [Nat.sub_eq_zero_of_le h]
    · rw [Int.toNat_eq_zero.mpr (by omega), Int.toNat_eq_zero.mpr (by omega)]
    · omega
  · intro h
    simp only [guard, Bool.or_eq_true, decide_eq_true_eq]
    by_cases hw : a.wrap = true
    · exact .inl hw
    right
    by_cases bad : n ≤ width ∨ a.hi ≤ -(n : Int) ∨ 0 ≤ a.lo
    · exact bad
    obtain ⟨i, hi, hn, hl⟩ : ∃ i, a.Admits i ∧ i < 0 ∧ -(n : Int) < i :=
      ⟨min a.hi (-1), by unfold Admits; omega⟩
    have e := h i hi
    simp [start, lowered, hw, signed, KVCache.adjusted, floor, hn] at e
    omega

/-- Unsigned coordinates and extents in row/column order. -/
@[ext] structure Point where
  row : Nat
  col : Nat
  deriving DecidableEq

def Point.swap (q : Point) : Point := ⟨q.col, q.row⟩
def Point.plus (q i : Point) : Point := ⟨q.row + i.row, q.col + i.col⟩
def Point.offset (q i : Point) : Point := ⟨q.row - i.row, q.col - i.col⟩
abbrev Point.Inside (i size : Point) := i.row < size.row ∧ i.col < size.col
abbrev Point.Fits (size parent : Point) :=
  0 < size.row ∧ size.row ≤ parent.row ∧ 0 < size.col ∧ size.col ≤ parent.col

structure Starts where
  writeRow : Int
  writeCol : Int
  readRow : Int
  readCol : Int

structure Plan where
  size : Point
  patch : Point
  view : Point
  writeRow : Axis
  writeCol : Axis
  readRow : Axis
  readCol : Axis

abbrev Plan.Fits (p : Plan) := p.patch.Fits p.size ∧ p.view.Fits p.size

abbrev Plan.Admits (p : Plan) (s : Starts) :=
  p.writeRow.Admits s.writeRow ∧ p.writeCol.Admits s.writeCol ∧
  p.readRow.Admits s.readRow ∧ p.readCol.Admits s.readCol

def Plan.guard (p : Plan) : Bool :=
  p.writeRow.guard p.size.row p.patch.row && p.writeCol.guard p.size.col p.patch.col &&
  p.readRow.guard p.size.row p.view.row && p.readCol.guard p.size.col p.view.col

def Plan.write (p : Plan) (s : Starts) : Point :=
  ⟨start p.size.row p.patch.row s.writeRow, start p.size.col p.patch.col s.writeCol⟩

def Plan.read (p : Plan) (s : Starts) : Point :=
  ⟨start p.size.row p.view.row s.readRow, start p.size.col p.view.col s.readCol⟩

def Plan.write' (p : Plan) (s : Starts) : Point :=
  ⟨p.writeRow.lowered p.size.row p.patch.row s.writeRow,
   p.writeCol.lowered p.size.col p.patch.col s.writeCol⟩

def Plan.read' (p : Plan) (s : Starts) : Point :=
  ⟨p.readRow.lowered p.size.row p.view.row s.readRow,
   p.readCol.lowered p.size.col p.view.col s.readCol⟩

/-- A plane is a total extension. Only coordinates in the indicated extent
are exposed by a tensor. The origin theorem below keeps them in bounds. -/
abbrev Plane (α : Type) := Point → α

structure Outputs (α : Type) where
  cache : α
  view : α
  deriving DecidableEq

inductive Port
  | cache
  | view

def Outputs.port {α : Type} (out : Outputs α) : Port → α
  | .cache => out.cache
  | .view => out.view

def Plan.extent (p : Plan) : Port → Point
  | .cache => p.size
  | .view => p.view

variable {α : Type}

def transpose (x : Plane α) : Plane α := fun i => x i.swap

abbrev covered (size base i : Point) :=
  base.row ≤ i.row ∧ i.row < base.row + size.row ∧
  base.col ≤ i.col ∧ i.col < base.col + size.col

def update (size base : Point) (x y : Plane α) : Plane α := fun i =>
  if covered size base i then y (i.offset base) else x i

def slice (base : Point) (x : Plane α) : Plane α := fun i => x (base.plus i)

def run (size write read : Point) (x y : Plane α) : Outputs (Plane α) :=
  let z := update size write x y
  ⟨z, slice read z⟩

def Plan.reference (p : Plan) (s : Starts) (x y : Plane α) : Outputs (Plane α) :=
  run p.patch (p.write s) (p.read s) x y

def Plan.deployed (p : Plan) (s : Starts) (x y : Plane α) : Outputs (Plane α) :=
  let z := run p.patch.swap (p.write' s).swap (p.read' s).swap (transpose x) (transpose y)
  ⟨transpose z.cache, transpose z.view⟩

theorem Plan.cancel_transposes (p : Plan) (s : Starts) (x y : Plane α) :
    p.deployed s x y = run p.patch (p.write' s) (p.read' s) x y := by
  simp only [deployed, run]
  congr 1 <;> funext i <;>
    simp [transpose, slice, update, Point.plus, Point.swap, covered, Point.offset,
      and_comm, and_left_comm, and_assoc]

/-- All inputs are quantified, including inputs never evaluated by a backend. -/
def Plan.Equivalent (p : Plan) : Prop :=
  ∀ s, p.Admits s → ∀ (β : Type) (x y : Plane β) (b : Port) (i : Point),
    i.Inside (p.extent b) → (p.reference s x y).port b i = (p.deployed s x y).port b i

/-- Updated cache provenance determines the write origin. A second input
labels each post-write position by its coordinates, revealing the read. -/
theorem run_injective {size u v r t : Point} (rows : 0 < size.row) (cols : 0 < size.col)
    (cache : ∀ (β : Type) (x y : Plane β), (run size u r x y).cache u = (run size v t x y).cache u)
    (view : ∀ (β : Type) (x y : Plane β),
      (run size u r x y).view ⟨0, 0⟩ = (run size v t x y).view ⟨0, 0⟩) :
    u = v ∧ r = t := by
  have writes := cache (Option Point) (fun _ => none) some
  simp [run, update, covered, Point.offset, rows, cols] at writes
  have eq : u = v := by ext <;> omega
  subst v
  refine ⟨rfl, ?_⟩
  have identity : update size u id u.plus = id := by
    funext i
    simp only [update, id_eq, Point.plus, Point.offset]
    split
    · rename_i h
      unfold covered at h
      ext <;> simp only <;> omega
    · rfl
  simpa [run, identity, slice, Point.plus, Point.ext_iff] using view Point id u.plus

/-- Only inspect an actual cache cell and an actual view cell. No
out-of-bounds value can distinguish the two implementations here. -/
theorem Plan.origins_equal {p : Plan} (fits : p.Fits) (h : p.Equivalent)
    (s : Starts) (hs : p.Admits s) : p.write s = p.write' s ∧ p.read s = p.read' s := by
  obtain ⟨⟨pr, pr', pc, pc'⟩, ⟨vr, _, vc, _⟩⟩ := fits
  have hw : (p.write s).Inside p.size := by
    have := start_fits s.writeRow pr'
    have := start_fits s.writeCol pc'
    simp only [Point.Inside, write]
    omega
  apply run_injective pr pc
  · intro β x y
    simpa only [reference, cancel_transposes, Outputs.port] using h s hs β x y .cache _ hw
  · intro β x y
    simpa only [reference, cancel_transposes, Outputs.port] using h s hs β x y .view ⟨0, 0⟩ ⟨vr, vc⟩

/-- A constant-size test is necessary and sufficient in this model. A
single admitted point witnesses that all four intervals are nonempty. -/
theorem Plan.guard_iff {p : Plan} {s : Starts} (fits : p.Fits) (sample : p.Admits s) :
    p.guard = true ↔ p.Equivalent := by
  have ⟨⟨pr, _, pc, _⟩, ⟨vr, _, vc, _⟩⟩ := fits
  obtain ⟨ur, uc, rr, rc⟩ := sample
  simp only [guard, Bool.and_eq_true, Axis.guard_iff _ _ _ pr (Int.le_trans ur.1 ur.2),
    Axis.guard_iff _ _ _ pc (Int.le_trans uc.1 uc.2),
    Axis.guard_iff _ _ _ vr (Int.le_trans rr.1 rr.2),
    Axis.guard_iff _ _ _ vc (Int.le_trans rc.1 rc.2)]
  constructor
  · rintro ⟨⟨⟨a,b⟩,c⟩,d⟩ t ⟨h,k,l,m⟩ β x y port i _
    rw [cancel_transposes]
    simp only [reference, write, write', read, read', a _ h, b _ k, c _ l, d _ m]
  · intro agree
    have eq := p.origins_equal fits agree
    exact ⟨⟨⟨fun i h => congrArg Point.row (eq { s with writeRow := i } ⟨h,uc,rr,rc⟩).1,
             fun i h => congrArg Point.col (eq { s with writeCol := i } ⟨ur,h,rr,rc⟩).1⟩,
             fun i h => congrArg Point.row (eq { s with readRow := i } ⟨ur,uc,h,rc⟩).2⟩,
             fun i h => congrArg Point.col (eq { s with readCol := i } ⟨ur,uc,rr,h⟩).2⟩

/-- A policy specifies exactly which signed adjustments the column-major
program retains. It does not change the shapes or the start intervals. -/
structure Policy where
  writeRow : Bool
  writeCol : Bool
  readRow : Bool
  readCol : Bool
  deriving DecidableEq

def Policy.Subset (a b : Policy) : Prop :=
  (a.writeRow = true → b.writeRow = true) ∧ (a.writeCol = true → b.writeCol = true) ∧
  (a.readRow = true → b.readRow = true) ∧ (a.readCol = true → b.readCol = true)

def Plan.policy (p : Plan) : Policy :=
  ⟨p.writeRow.wrap, p.writeCol.wrap, p.readRow.wrap, p.readCol.wrap⟩

def Plan.specialize (p : Plan) (m : Policy) : Plan :=
  { p with
    writeRow := { p.writeRow with wrap := m.writeRow }
    writeCol := { p.writeCol with wrap := m.writeCol }
    readRow := { p.readRow with wrap := m.readRow }
    readCol := { p.readCol with wrap := m.readCol } }

def Axis.needed (a : Axis) (n width : Nat) : Bool :=
  decide (width < n ∧ a.lo < 0 ∧ -(n : Int) < a.hi)

def Plan.minimum (p : Plan) : Policy :=
  ⟨p.writeRow.needed p.size.row p.patch.row, p.writeCol.needed p.size.col p.patch.col,
   p.readRow.needed p.size.row p.view.row, p.readCol.needed p.size.col p.view.col⟩

theorem Axis.needed_iff (a : Axis) (n width : Nat) (flag : Bool) :
    ({ a with wrap := flag } : Axis).guard n width = true ↔
      (a.needed n width = true → flag = true) := by
  cases flag <;> simp [guard, needed] <;> omega

/-- Characterize every valid specialization by inclusion, with two positive
window extents and a witness for the nonempty deployment intervals. -/
theorem Plan.specialize_iff {p : Plan} {s : Starts} (fits : p.Fits) (sample : p.Admits s)
    (m : Policy) : (p.specialize m).Equivalent ↔ p.minimum.Subset m := by
  rw [← Plan.guard_iff (p := p.specialize m) (s := s) fits sample]
  simp only [guard, specialize, Bool.and_eq_true, Axis.needed_iff, minimum,
    Policy.Subset, and_assoc]

def Plan.Least (p : Plan) : Prop :=
  p.Equivalent ∧ ∀ m, (p.specialize m).Equivalent → p.policy.Subset m

/-- Source coordinates distinguish the two operands even when all words coincide. -/
inductive Origin
  | original (atIndex : Point)
  | patch (atIndex : Point)
  deriving DecidableEq

/-- An in-bounds cell distinguishing the model at an admitted start tuple. -/
abbrev Plan.Disagrees (p : Plan) (s : Starts) (b : Port) (i : Point) :=
  p.Admits s ∧ i.Inside (p.extent b) ∧
  (p.reference s Origin.original Origin.patch).port b i ≠
  (p.deployed s Origin.original Origin.patch).port b i

def Origin.InBounds (p : Plan) : Origin → Prop
  | .original i => i.Inside p.size
  | .patch i => i.Inside p.patch

def Origin.fetch (x y : Plane α) : Origin → α
  | .original i => x i
  | .patch i => y i

/-- Direct provenance calculation. A view coordinate is relative to the
clamped read start. Test membership in the write rectangle in cache space. -/
def Plan.origin (p : Plan) (s : Starts) (b : Port) (i : Point) : Origin :=
  let j := match b with
    | .cache => i
    | .view => (p.read s).plus i
  if covered p.patch (p.write s) j then .patch (j.offset (p.write s)) else .original j

theorem Plan.provenance (p : Plan) (s : Starts) (x y : Plane α) (b : Port) (i : Point) :
    (p.reference s x y).port b i = (p.origin s b i).fetch x y := by
  cases b <;> simp only [reference, run, Outputs.port, slice, update, origin] <;>
    split <;> rfl

theorem Plan.in_bounds {p : Plan} (fits : p.Fits) (s : Starts) (b : Port)
    {i : Point} (hi : i.Inside (p.extent b)) : (p.origin s b i).InBounds p := by
  have aux (j : Point) (hj : j.Inside p.size) :
      Origin.InBounds p (if covered p.patch (p.write s) j then
        .patch (j.offset (p.write s)) else .original j) := by
    split
    · rename_i h
      simp only [covered, Origin.InBounds, Point.Inside, Point.offset] at *
      omega
    · exact hj
  cases b with
  | cache => exact aux i hi
  | view =>
    apply aux ((p.read s).plus i)
    have := start_fits s.readRow fits.2.2.1
    have := start_fits s.readCol fits.2.2.2.2
    simp only [Point.Inside, extent, Point.plus, read] at hi ⊢
    omega

def Point.index (size i : Point) := i.row * size.col + i.col

theorem Point.index_lt {size i : Point} (h : i.Inside size) :
    size.index i < size.row * size.col := by
  have m := Nat.mul_le_mul_right size.col h.1
  rw [Nat.succ_mul] at m
  exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left h.2 _) m

theorem Point.index_injective {size i j : Point} (hi : i.Inside size) (hj : j.Inside size)
    (h : size.index i = size.index j) : i = j := by
  have ordered (a b : Point) (ha : a.Inside size) (lt : a.row < b.row) :
      size.index a < size.index b := by
    have m := Nat.mul_le_mul_right size.col lt
    rw [Nat.succ_mul] at m
    exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left ha.2 _) (Nat.le_trans m (Nat.le_add_right ..))
  have row : i.row = j.row := by
    rcases Nat.lt_trichotomy i.row j.row with hlt | he | hgt
    · exact False.elim ((Nat.ne_of_lt (ordered i j hi hlt)) h)
    · exact he
    · exact False.elim ((Nat.ne_of_lt (ordered j i hj hgt)) h.symm)
  simp only [index, row, Nat.add_right_inj] at h
  exact Point.ext row h

def Origin.code (p : Plan) : Origin → Nat
  | .original i => p.size.index i
  | .patch i => p.size.row * p.size.col + p.patch.index i

/-- The second CPU run uses these unique row-major IDs. -/
theorem Origin.code_injective {p : Plan} {x y : Origin} (hx : x.InBounds p) (hy : y.InBounds p)
    (same : x.code p = y.code p) : x = y := by
  cases x <;> cases y <;> simp only [InBounds, code, Nat.add_right_inj] at hx hy same
  · exact congrArg _ (Point.index_injective hx hy same)
  · have := Point.index_lt hx
    omega
  · have := Point.index_lt hy
    omega
  · exact congrArg _ (Point.index_injective hx hy same)

/-- The sign-handling graph really uses signed i32 instructions. Addition
wraps modulo 2^32, but only the safe sums survive the select. -/
def signed32 (n : Nat) (i : Int32) : Int32 :=
  let sum := i + Int32.ofNat n
  if i < 0 then sum else i

theorem signed32_exact {n : Nat} (size : n < 2^31) (i : Int32) :
    (signed32 n i).toInt = signed n i.toInt := by
  simp only [signed32, Int32.lt_iff_toInt_lt, Int32.toInt_zero, signed]
  split
  · have h := signed_fits size (i := i.toInt) ⟨i.le_toInt, i.toInt_lt⟩
    rename_i neg
    rw [signed, ite_eq_left neg] at h
    rw [Int32.toInt_add, Int32.toInt_ofNat_of_lt size, Int.bmod_eq_of_le] <;> omega
  · rfl

def Axis.Machine (a : Axis) (n width : Nat) : Prop :=
  ∀ i : Int32, a.Admits i.toInt →
    let selected := if a.wrap then signed32 n i else i
    let lower : Int32 := if selected < 0 then 0 else selected
    KVCache.adjusted n width (signed32 n i).toInt = KVCache.adjusted n width lower.toInt

theorem Axis.machine {a : Axis} {n width : Nat} (size : n < 2^31)
    (pos : 0 < width) (range : a.lo ≤ a.hi) (h : a.guard n width = true) :
    a.Machine n width := by
  intro i hi
  have e := (a.guard_iff n width pos range).mp h _ hi
  have floor (j : Int32) : (if j < 0 then (0 : Int32) else j).toInt = max 0 j.toInt := by
    simp only [Int32.lt_iff_toInt_lt, Int32.toInt_zero]
    split
    · rw [Int32.toInt_zero]
      omega
    · omega
  dsimp only
  rw [floor, signed32_exact size]
  unfold start lowered at e
  split <;> simp_all [signed32_exact size]

def Plan.Machine (p : Plan) : Prop :=
  p.writeRow.Machine p.size.row p.patch.row ∧ p.writeCol.Machine p.size.col p.patch.col ∧
  p.readRow.Machine p.size.row p.view.row ∧ p.readCol.Machine p.size.col p.view.col

theorem Plan.machine {p : Plan} {s : Starts} (fits : p.Fits) (sample : p.Admits s)
    (size : p.size.row < 2^31 ∧ p.size.col < 2^31) (guard : p.guard = true) : p.Machine := by
  obtain ⟨⟨pr, _, pc, _⟩, ⟨vr, _, vc, _⟩⟩ := fits
  obtain ⟨ur, uc, rr, rc⟩ := sample
  simp only [Plan.guard, Bool.and_eq_true] at guard
  obtain ⟨⟨⟨h,k⟩,l⟩,m⟩ := guard
  exact ⟨Axis.machine size.1 pr (Int.le_trans ur.1 ur.2) h,
         Axis.machine size.2 pc (Int.le_trans uc.1 uc.2) k,
         Axis.machine size.1 vr (Int.le_trans rr.1 rr.2) l,
         Axis.machine size.2 vc (Int.le_trans rc.1 rc.2) m⟩

/-- Encode the transposed implementation's effective offsets as fresh
nonnegative starts to run in the reference orientation. -/
def Plan.effective (p : Plan) (s : Starts) : Starts :=
  ⟨(p.write' s).row, (p.write' s).col, (p.read' s).row, (p.read' s).col⟩

theorem Axis.idempotent (a : Axis) (n width : Nat) (i : Int) :
    start n width (a.lowered n width i) = a.lowered n width i := by
  unfold start signed
  rw [ite_eq_right (by omega)]
  simp [KVCache.adjusted, lowered]

theorem Plan.as_reference {α : Type} (p : Plan) (s : Starts) (x y : Plane α) :
    p.deployed s x y = p.reference (p.effective s) x y := by
  simp only [cancel_transposes, reference, effective, write, read, write', read', Axis.idempotent]

def Plan.idBase (p : Plan) : Plane Int := fun i => (Origin.original i).code p
def Plan.idPatch (p : Plan) : Plane Int := fun i => (Origin.patch i).code p

theorem Plan.probe (p : Plan) (s : Starts) (b : Port) (i : Point) :
    (p.reference s p.idBase p.idPatch).port b i = ((p.origin s b i).code p : Int) := by
  rw [provenance]
  cases p.origin s b i <;> rfl

/-- In this fragment, for a fixed start and output cell, one source-ID
probe distinguishes exactly the mappings distinguishable by any payload. -/
theorem Plan.probe_iff {p : Plan} (fits : p.Fits) (s : Starts) (b : Port) {i : Point}
    (hi : i.Inside (p.extent b)) :
    (p.reference s p.idBase p.idPatch).port b i = (p.deployed s p.idBase p.idPatch).port b i ↔
    ∀ (β : Type) (x y : Plane β), (p.reference s x y).port b i = (p.deployed s x y).port b i := by
  constructor
  · intro h β x y
    rw [as_reference, probe, probe] at h
    have same := Origin.code_injective (in_bounds fits s b hi)
      (in_bounds fits (p.effective s) b hi) (Int.ofNat_inj.mp h)
    rw [as_reference, provenance, provenance, same]
  · exact fun h => h Int p.idBase p.idPatch

abbrev Matrix := List (List Int)

def sized (m : Matrix) (size : Point) : Bool :=
  decide (m.length = size.row) && m.all (fun row => decide (row.length = size.col))

def lookup (m : Matrix) (i : Point) := m[i.row]?.bind (·[i.col]?)

def load (m : Matrix) : Plane Int := fun i => (lookup m i).getD 0

theorem lookup_load {m : Matrix} {size i : Point} (ok : sized m size = true)
    (hi : i.Inside size) : lookup m i = some (load m i) := by
  simp only [sized, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at ok
  have row : i.row < m.length := ok.1.symm ▸ hi.1
  have col : i.col < m[i.row].length := (ok.2 _ (List.getElem_mem row)).symm ▸ hi.2
  simp [load, lookup, List.getElem?_eq_getElem row, List.getElem?_eq_getElem col]

def dump (size : Point) (x : Plane Int) : Matrix :=
  (List.range size.row).map fun r => (List.range size.col).map fun c => x ⟨r, c⟩

theorem lookup_dump {size i : Point} (x : Plane Int) (hi : i.Inside size) :
    lookup (dump size x) i = some (x i) := by
  simp [lookup, dump, List.getElem?_map, List.getElem?_range hi.1, List.getElem?_range hi.2]

def save (p : Plan) (out : Outputs (Plane Int)) : Outputs Matrix :=
  ⟨dump p.size out.cache, dump p.view out.view⟩

theorem lookup_save {p : Plan} (out : Outputs (Plane Int)) (b : Port) {i : Point}
    (hi : i.Inside (p.extent b)) :
    lookup ((save p out).port b) i = some (out.port b i) := by
  cases b <;> exact lookup_dump _ hi

structure Observation where
  words : Outputs Matrix
  probe : Outputs Matrix
  deriving DecidableEq

/-- Concrete data, reference observations and transposed deployment observations. -/
structure Record where
  plan : Plan
  starts : Starts
  original : Matrix
  patch : Matrix
  source : Observation
  target : Observation

def Record.word (r : Record) : Origin → Option Int
  | .original i => lookup r.original i
  | .patch i => lookup r.patch i

def Record.predict (r : Record) (f : Plane Int → Plane Int → Outputs (Plane Int)) :
    Observation :=
  ⟨save r.plan (f (load r.original) (load r.patch)),
   save r.plan (f r.plan.idBase r.plan.idPatch)⟩

/-- Replay each CPU result against its *own* graph, including the address run. -/
def Record.replay (r : Record) : Bool :=
  decide (r.plan.Fits ∧ r.plan.Admits r.starts ∧
    r.plan.size.row < 2^31 ∧ r.plan.size.col < 2^31) &&
  sized r.original r.plan.size && sized r.patch r.plan.patch &&
  decide (r.source = r.predict (r.plan.reference r.starts)) &&
  decide (r.target = r.predict (r.plan.deployed r.starts))

def check (r : Record) : Bool := r.replay && r.plan.guard

/-- Each observed word and address comes from a single in-bounds operand
coordinate. For every allowed start tuple, arbitrary payloads agree. -/
structure Correct (r : Record) : Prop where
  uniform : r.plan.Equivalent
  machine : r.plan.Machine
  fits : r.plan.Fits
  sampled : r.plan.Admits r.starts
  same : r.source = r.target
  origins (s : Starts) (b : Port) (i : Point) (hi : i.Inside (r.plan.extent b)) :
    (r.plan.origin s b i).InBounds r.plan
  measured (b : Port) (i : Point) (hi : i.Inside (r.plan.extent b)) :
    let o := r.plan.origin r.starts b i
    (∃ v, r.word o = some v ∧ lookup (r.source.words.port b) i = some v) ∧
    lookup (r.source.probe.port b) i = some (o.code r.plan : Int) ∧
    ∀ other : Origin, other.InBounds r.plan →
      lookup (r.source.probe.port b) i = some (other.code r.plan : Int) → other = o

/-- An accepted replay entails data-independent equivalence and pins each
observed word to its actual source in the recorded operand matrices. -/
theorem sound {r : Record} (ok : check r = true) : Correct r := by
  simp only [check, Record.replay, Bool.and_eq_true, decide_eq_true_eq] at ok
  obtain ⟨⟨⟨⟨⟨⟨fits, sampled, size⟩, base⟩, patch⟩, source⟩, target⟩, guard⟩ := ok
  have equiv := (Plan.guard_iff fits sampled).mp guard
  refine ⟨equiv, Plan.machine fits sampled size guard, fits, sampled, ?_,
          fun s b _ hi => Plan.in_bounds fits s b hi, ?_⟩
  · rw [source, target]
    have ⟨u, v⟩ := Plan.origins_equal fits equiv _ sampled
    apply congrArg r.predict
    funext x y
    simp only [Plan.reference, Plan.cancel_transposes, u, v]
  · intro b i hi
    rw [source]
    simp only [Record.predict, lookup_save _ _ hi, Plan.probe]
    rw [Plan.provenance]
    have within := Plan.in_bounds fits r.starts b hi
    refine ⟨?_, True.intro, ?_⟩
    · cases e : r.plan.origin r.starts b i <;> rw [e] at within
      · exact ⟨_, lookup_load base within, rfl⟩
      · exact ⟨_, lookup_load patch within, rfl⟩
    · intro other ho h
      exact Origin.code_injective ho within (Int.ofNat_inj.mp (Option.some.inj h).symm)

/-- For a recompiled candidate we can certify both safety and that every
single retained sign adjustment is necessary within this family. -/
theorem least {r : Record} (ok : Correct r) (minimal : r.plan.policy = r.plan.minimum) :
    r.plan.Least := by
  refine ⟨ok.uniform, fun m hm => ?_⟩
  rw [minimal]
  exact (Plan.specialize_iff ok.fits ok.sampled m).mp hm

/-- For a faithful pair of recordings a failed guard is a real semantic
distinction, even if the measured tensor values all coincide. -/
theorem inequivalent {r : Record} (observed : r.replay = true) (bad : check r = false) :
    ¬r.plan.Equivalent := by
  intro h
  have valid := observed
  simp only [Record.replay, Bool.and_eq_true, decide_eq_true_eq] at valid
  obtain ⟨⟨⟨⟨⟨fits, sampled, _⟩, _⟩, _⟩, _⟩, _⟩ := valid
  simp [check, observed, (Plan.guard_iff fits sampled).mpr h] at bad

end StableHLO.Window
