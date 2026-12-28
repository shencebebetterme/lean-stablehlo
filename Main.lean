import StableHLO
import Lean.Data.Json

open Lean StableHLO

namespace CLI

def fields (j : Json) (expected : List String) : Except String Unit := do
  let obj ← j.getObj?
  for (k, _) in obj.toList do
    unless expected.contains k do throw s!"unexpected field '{k}'"
  for k in expected do
    unless obj.contains k do throw s!"missing field '{k}'"

def naturals (j : Json) (key : String) : Except String (List Nat) := do
  let xs ← (j.getObjValAs? (List Nat) key).mapError fun _ =>
    s!"'{key}' must be an array of nonnegative integers"
  if xs.any (· > 9223372036854775807) then
    throw s!"'{key}' entries must fit in signed 64 bits"
  return xs

def decodeOp (j : Json) : Except String Op := do
  let name ← j.getObjValAs? String "op"
  let shape ← naturals j "shape"
  match name with
  | "reshape" =>
    fields j ["op", "shape"]
    return .reshape shape
  | "transpose" =>
    fields j ["op", "shape", "permutation"]
    return .transpose shape (← naturals j "permutation")
  | "broadcast_in_dim" =>
    fields j ["op", "shape", "broadcast_dimensions"]
    return .broadcastInDim shape (← naturals j "broadcast_dimensions")
  | _ => throw s!"unsupported operator '{name}'"

def decodeOps (j : Json) (key : String) : Except String (List Op) := do
  let ops ← (← j.getObjVal? key).getArr?
  ops.toList.zipIdx.mapM fun (op, k) => (decodeOp op).mapError fun msg => s!"{key} op[{k}] {msg}"

def methodName : Method → String
  | .normalize => "normalize"
  | .axes => "axes"
  | .scan => "scan"

def location {s : Shape} (j : Index s) : Json :=
  Json.mkObj [("index", toJson j.coords), ("offset", toJson j.encode.val)]

def evaluate {s : Shape} (pair : StableHLO.Pair s) (limit : Nat) : UInt32 × Json :=
  let p := pair.before
  let q := pair.after
  let data := [("input_shape", toJson s), ("output_shape", toJson pair.output),
    ("output_elements", toJson pair.output.prod),
    ("before_steps", toJson p.length), ("after_steps", toJson q.length),
    ("normalized_before_steps", toJson p.normalize.length),
    ("normalized_after_steps", toJson q.normalize.length)]
  match p.check q limit with
  | .equivalent m =>
    (0, Json.mkObj <| data ++ [("status", Json.str "equivalent"), ("method", toJson (methodName m))])
  | .different m j =>
    let witness := Json.mkObj [("output", location j),
      ("before_input", location (p.pull j)), ("after_input", location (q.pull j))]
    (1, Json.mkObj <| data ++ [("status", Json.str "different"), ("method", toJson (methodName m)),
      ("witness", witness)])
  | .unknown =>
    (3, Json.mkObj <| data ++ [("status", Json.str "unknown"), ("method", Json.str "scan"),
      ("positions_checked", toJson limit)])

def parseRequest (data : Json) : Except String Request := do
  fields data ["input", "before", "after"]
  return ⟨← naturals data "input", ← decodeOps data "before", ← decodeOps data "after"⟩

-- Emit only the constructors of the typed request and numeric literals.
-- No string from a JSON document is interpolated into the Lean source.
def printOp : Op → String
  | .reshape s => s!".reshape {s}"
  | .transpose s dims => s!".transpose {s} {dims}"
  | .broadcastInDim s dims => s!".broadcastInDim {s} {dims}"

def printOps (ops : List Op) : String :=
  "[" ++ String.intercalate ",\n   " (ops.map printOp) ++ "]"

def certificate (r : Request) (limit : Nat) : Option String :=
  let intro := "import StableHLO\nopen StableHLO\n\n" ++
    "def rewrite : Request :=\n" ++
    s!"  ⟨{r.input},\n   {printOps r.before},\n   {printOps r.after}⟩\n\n" ++
    "theorem checked : rewrite."
  let proof := " (by decide +kernel)\n\n#print axioms checked"
  match r.result limit with
  | .equivalent => some (intro ++
      s!"Equivalent :=\n  rewrite.equivalent_of_result {limit}" ++ proof)
  | .different out lhs rhs => some (intro ++
      s!"Different {out} {lhs} {rhs} :=\n  rewrite.different_of_result {limit} _ _ _" ++ proof)
  | .invalid | .unknown => none

def parseFeed (j : Json) : Except String Dot.Feed := do
  fields j ["ops", "batching_dimensions", "contracting_dimensions"]
  return ⟨← decodeOps j "ops", ← naturals j "batching_dimensions",
    ← naturals j "contracting_dimensions"⟩

def parseDotOp (j : Json) : Except String Dot.Operation := do
  fields j ["lhs", "rhs", "shape"]
  return ⟨← parseFeed (← j.getObjVal? "lhs"), ← parseFeed (← j.getObjVal? "rhs"),
    ← naturals j "shape"⟩

def parseDot (j : Json) : Except String Dot.Request := do
  fields j ["kind", "lhs_input", "rhs_input", "before", "after"]
  unless (← j.getObjValAs? String "kind") == "dot_general" do
    throw "expected kind 'dot_general'"
  return ⟨← naturals j "lhs_input", ← naturals j "rhs_input",
    ← parseDotOp (← j.getObjVal? "before"), ← parseDotOp (← j.getObjVal? "after")⟩

def sideName : Dot.Side → String
  | .lhs => "lhs"
  | .rhs => "rhs"

def evaluateDot {s t : Shape} (pair : Dot.Pair s t) (limit : Nat) : UInt32 × Json :=
  let g := pair.geometry
  let data := [("kind", Json.str "dot_general"), ("output_shape", toJson g.output),
    ("contracting_shape", toJson g.contracting), ("ordered_pairs", toJson (g.output.prod *
      g.contracting.prod))]
  match pair.compare limit with
  | .same => (0, Json.mkObj <| data ++ [("status", Json.str "same_inputs")])
  | .mismatch side out lhs rhs =>
    let witness := Json.mkObj [("side", toJson (sideName side)), ("canonical", toJson out),
      ("before_input", toJson lhs), ("after_input", toJson rhs)]
    (1, Json.mkObj <| data ++ [("status", Json.str "operand_mismatch"), ("witness", witness)])
  | .unknown => (3, Json.mkObj <| data ++ [("status", Json.str "unknown")])
  | .invalid => (2, Json.mkObj [("status", Json.str "invalid")])

def printFeed (f : Dot.Feed) : String :=
  s!"⟨{printOps f.ops}, {f.batching}, {f.contracting}⟩"

def printDotOp (op : Dot.Operation) : String :=
  s!"⟨{printFeed op.lhs},\n    {printFeed op.rhs},\n    {op.output}⟩"

def dotCertificate (r : Dot.Request) (limit : Nat) : Option String :=
  let intro := "import StableHLO\nopen StableHLO\n\n" ++
    "def rewrite : Dot.Request :=\n" ++
    s!"  ⟨{r.lhsInput}, {r.rhsInput},\n   {printDotOp r.before},\n   {printDotOp r.after}⟩\n\n" ++
    "theorem checked : rewrite."
  let proof := " (by decide +kernel)\n\n#print axioms checked"
  match r.result limit with
  | .same => some (intro ++ s!"SameInputs :=\n  rewrite.same_of_result {limit}" ++ proof)
  | .mismatch side out lhs rhs =>
    some (intro ++ s!"Mismatch .{sideName side} {out} {lhs} {rhs} :=\n" ++
      s!"  rewrite.mismatch_of_result {limit} _ _ _ _" ++ proof)
  | .invalid | .unknown => none

def checkText (text : String) (limit : Nat) (emitLean : Bool) :
    Except String (UInt32 × String) := do
  let j ← Json.parse text
  if (← j.getObj?).contains "kind" then
    let request ← parseDot j
    let (code, result) := evaluateDot (← request.lower) limit
    if emitLean then
      if let some src := dotCertificate request limit then return (code, src)
    return (code, result.compress)
  else
    let request ← parseRequest j
    let (code, result) := evaluate (← request.lower) limit
    if emitLean then
      if let some src := certificate request limit then return (code, src)
    return (code, result.compress)

def invalid (msg : String) : IO UInt32 := do
  IO.println (Json.mkObj [("status", Json.str "invalid"), ("error", toJson msg)]).compress
  return 2

def process (text : String) (limit : Nat) (emitLean : Bool) : IO UInt32 := do
  match checkText text limit emitLean with
  | .error msg => invalid msg
  | .ok (code, result) =>
    IO.println result
    return code

def parsePack (text : String) : Except String (Gather.Request × Array Nat) := do
  let j ← Json.parse text
  fields j ["frame", "depth", "widths", "starts", "swaps", "indices"]
  let r : Gather.Request := ⟨← naturals j "frame", ← j.getObjValAs? Nat "depth",
    ← naturals j "widths", ← naturals j "starts", ← j.getObjValAs? Gather.Swaps "swaps"⟩
  return (r, (← naturals j "indices").toArray)

/-- Native execution of the predicate appearing in the generated theorem.
    File IO, extraction, serialization and the compiled checker are trusted. -/
def checkPack (file input packed sums : String) : IO UInt32 := do
  try
    match parsePack (← IO.FS.readFile file) with
    | .error msg => invalid msg
    | .ok (r, indices) =>
      let source ← IO.FS.readBinFile input
      let bank ← IO.FS.readBinFile packed
      let totals ← IO.FS.readBinFile sums
      let ok := r.verify indices source bank totals
      IO.println (Json.mkObj [("accepted", toJson ok), ("depth", toJson r.depth),
        ("rows", toJson r.widths.sum), ("bytes", toJson bank.size)]).compress
      return if ok then 0 else 1
  catch e => invalid e.toString

/-- Optional local check on adjacent pairs in one concrete bank. -/
def checkPairs (file mode packed : String) : IO UInt32 := do
  try
    match parsePack (← IO.FS.readFile file) with
    | .error msg => invalid msg
    | .ok (r, _) =>
      unless r.Formed do return ← invalid "invalid gather plan"
      unless r.depth % 2 = 0 do return ← invalid "pair check requires an even depth"
      let lanes : Gather.Lanes ← match mode with
        | "raw" => pure .raw
        | "centered" => pure .centered
        | _ => return ← invalid "expected raw or centered lanes"
      let bank ← IO.FS.readBinFile packed
      unless bank.size = r.widths.sum * r.depth do return ← invalid "incorrect bank size"
      let ok := r.scan lanes bank
      IO.println (Json.mkObj [("accepted", toJson ok), ("lanes", toJson mode),
        ("pairs", toJson (bank.size / 2))]).compress
      return if ok then 0 else 1
  catch e => invalid e.toString

def defaultLimit := 65536

def usage := "Usage: shlo-check [--emit-lean] [--limit N] FILE.json|-\n" ++
  "Compare static layout chains or dot_general operand paths. The default scan limit is 65536.\n" ++
  "--pack-data PLAN.json SOURCE.bin BANK.bin SUMS.i32 verifies packed projection data.\n" ++
  "--pack-pairs PLAN.json raw|centered BANK.bin checks adjacent signed-word partial sums.\n" ++
  "--emit-lean prints a kernel-replayable Lean statement for a decisive result.\n" ++
  "Exit codes: 0 equal inputs, 1 mismatch, 2 invalid, 3 unknown."

def run (file : String) (limit : Nat) (emitLean : Bool) : IO UInt32 := do
  try
    let input ← if file == "-" then (← IO.getStdin).readToEnd else IO.FS.readFile file
    process input limit emitLean
  catch e => invalid e.toString

end CLI

def main (args : List String) : IO UInt32 := do
  if let ["--pack-data", file, input, bank, sums] := args then return ← CLI.checkPack file input bank sums
  if let ["--pack-pairs", file, mode, bank] := args then return ← CLI.checkPairs file mode bank
  let (emitLean, rest) := match args with
    | "--emit-lean" :: rest => (true, rest)
    | _ => (false, args)
  match rest with
  | ["--help"] | ["-h"] => IO.println CLI.usage; return 0
  | [file] => CLI.run file CLI.defaultLimit emitLean
  | ["--limit", bound, file] =>
    match bound.toNat? with
    | none => CLI.invalid "--limit must be a nonnegative integer"
    | some limit => CLI.run file limit emitLean
  | _ => CLI.invalid CLI.usage
