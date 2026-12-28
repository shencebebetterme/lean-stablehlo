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

def parseRequest (input : String) : Except String Request := do
  let data ← Json.parse input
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

def invalid (msg : String) : IO UInt32 := do
  IO.println (Json.mkObj [("status", Json.str "invalid"), ("error", toJson msg)]).compress
  return 2

def process (text : String) (limit : Nat) (emitLean : Bool) : IO UInt32 := do
  let request ← match parseRequest text with
    | .error msg => return ← invalid msg
    | .ok r => pure r
  match request.lower with
  | .error msg => invalid msg
  | .ok pair =>
    let (code, result) := evaluate pair limit
    if emitLean then
      if let some src := certificate request limit then
        IO.println src
        return code
    IO.println result.compress
    return code

def defaultLimit := 65536

def usage := "Usage: shlo-check [--emit-lean] [--limit N] FILE.json|-\n" ++
  "Compare static StableHLO layout chains. The default scan limit is 65536.\n" ++
  "--emit-lean prints a kernel-replayable Lean statement for a decisive result.\n" ++
  "Exit codes: 0 equivalent, 1 different, 2 invalid, 3 unknown."

def run (file : String) (limit : Nat) (emitLean : Bool) : IO UInt32 := do
  try
    let input ← if file == "-" then (← IO.getStdin).readToEnd else IO.FS.readFile file
    process input limit emitLean
  catch e => invalid e.toString

end CLI

def main (args : List String) : IO UInt32 := do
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
