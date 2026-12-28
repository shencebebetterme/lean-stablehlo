import StableHLO
import Lean
open Lean
run_cmd do
  let env ← getEnv
  for (name, info) in env.constants do
    if info.isTheorem && !name.isInternal && !isPrivateName name then
      let some idx := env.getModuleIdxFor? name | continue
      if (`StableHLO).isPrefixOf env.header.moduleNames[idx.toNat]! then
        if name.toString.toName != name then throwError "unsupported theorem name {name}"
        IO.println name.toString
