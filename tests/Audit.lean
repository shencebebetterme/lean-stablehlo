import StableHLO
import Lean

#print axioms StableHLO.Index.encode_lt_iff_lex
#print axioms StableHLO.Index.decode_encode
#print axioms StableHLO.Index.encode_decode
#print axioms StableHLO.reshape_reshape
#print axioms StableHLO.transpose_inverse
#print axioms StableHLO.transpose_broadcast
#print axioms StableHLO.Broadcast.witness_none_iff
#print axioms StableHLO.Path.normalize_sound
#print axioms StableHLO.Path.check_equivalent
#print axioms StableHLO.Path.check_different
#print axioms StableHLO.Path.check_complete_within_limit
#print axioms StableHLO.Request.equivalent_of_result
#print axioms StableHLO.Request.different_of_result
#print axioms StableHLO.Index.coords_join
#print axioms StableHLO.Dot.argument_at
#print axioms StableHLO.Dot.absorb_rhs_transpose
#print axioms StableHLO.Dot.evaluate_congr
#print axioms StableHLO.Dot.Request.same_of_result
#print axioms StableHLO.Dot.Request.mismatch_of_result
#print axioms StableHLO.Dot.absorb_lhs_transpose
#print axioms StableHLO.Path.normalize_length
#print axioms StableHLO.Path.normalize_axes_length
#print axioms StableHLO.Path.check_axes_limit_irrelevant
#print axioms StableHLO.Path.check_axes_complete
#print axioms StableHLO.Path.check_distinguishes
#print axioms StableHLO.Broadcast.pull_eq_iff
#print axioms StableHLO.Path.composeAxes_iff
#print axioms StableHLO.Path.composeAxes_pull
#print axioms StableHLO.Path.composeAxes_append
#print axioms StableHLO.Path.fusion_iff
#print axioms StableHLO.Path.fuse_in_context
#print axioms StableHLO.Path.fuse_shorter

#print axioms StableHLO.Reduction.Shard.append_left
#print axioms StableHLO.Reduction.Shard.append_right
#print axioms StableHLO.Reduction.Shard.column_concatenate
#print axioms StableHLO.Reduction.Reducer.split
#print axioms StableHLO.Reduction.Reducer.reordered
#print axioms StableHLO.Reduction.Schedule.eval_eq
#print axioms StableHLO.Reduction.Schedule.split
#print axioms StableHLO.Reduction.Schedule.machine_eq
#print axioms StableHLO.Reduction.Sum.bounds
#print axioms StableHLO.Reduction.Sum.exact
#print axioms StableHLO.Reduction.Sum.sharp
#print axioms StableHLO.Reduction.Kind.comm
#print axioms StableHLO.Reduction.Kind.exact
#print axioms StableHLO.Reduction.Plan.uses_once
#print axioms StableHLO.Reduction.Request.schedules_exist
#print axioms StableHLO.Reduction.Request.correct

#print axioms StableHLO.Conv.Window.fits
#print axioms StableHLO.Conv.Window.source_some
#print axioms StableHLO.Conv.Window.source_none
#print axioms StableHLO.Conv.same_sound
#print axioms StableHLO.Conv.Request.preserves_of_accepts
#print axioms StableHLO.Conv.Example.counterexample
#print axioms StableHLO.Conv.ImageStem.checked

#print axioms StableHLO.Projection.scheduled
#print axioms StableHLO.Projection.sharp
#print axioms StableHLO.Projection.recenter
#print axioms StableHLO.Projection.affine_exact
#print axioms StableHLO.QKV.Request.pack_concat
#print axioms StableHLO.QKV.Request.fused_argument
#print axioms StableHLO.QKV.Request.correct_iff
#print axioms StableHLO.QKV.Request.correct_affine
#print axioms StableHLO.QKV.Request.realizes_ordered
#print axioms StableHLO.QKV.Request.CorrectAffine.kernel_eq
#print axioms StableHLO.QKV.Request.CorrectAffine.in_context
#print axioms StableHLO.QKV.MiniLM.preserved
#print axioms StableHLO.QKV.MiniLM.checked
#print axioms StableHLO.QKV.MiniLM.witness
#print axioms StableHLO.QKV.MiniLM.rejected

#print axioms StableHLO.KVCache.adjusted_exact
#print axioms StableHLO.KVCache.read_update
#print axioms StableHLO.KVCache.clamp_overwrites
#print axioms StableHLO.KVCache.Represents.append
#print axioms StableHLO.KVCache.State.Valid.trace
#print axioms StableHLO.GQA.reshape_head
#print axioms StableHLO.GQA.reshape_merge
#print axioms StableHLO.GQA.expand_grouped
#print axioms StableHLO.GQA.expand_tiled
#print axioms StableHLO.GQA.Route.compatible_iff
#print axioms StableHLO.GQA.CacheRequest.correct_iff
#print axioms StableHLO.GQA.CacheRequest.trace
#print axioms StableHLO.GQA.Ranked.argument
#print axioms StableHLO.GQA.DotRequest.same_iff
#print axioms StableHLO.GQA.DotRequest.SameInputs.evaluate
#print axioms StableHLO.GQA.Qwen.prefill
#print axioms StableHLO.GQA.Qwen.decode
#print axioms StableHLO.GQA.Qwen.both_products
#print axioms StableHLO.GQA.Qwen.wrong_heads
#print axioms StableHLO.GQA.replicate_at
#print axioms StableHLO.GQA.exchange_at
#print axioms StableHLO.GQA.HoistRequest.correct_iff
#print axioms StableHLO.GQA.HoistRequest.Correct.in_context
#print axioms StableHLO.GQA.HoistRequest.transpose_volume
#print axioms StableHLO.GQA.Singleton.argument_eq
#print axioms StableHLO.GQA.DotRequest.single_iff
#print axioms StableHLO.Intervention.seek_spec
#print axioms StableHLO.Intervention.neighbors
#print axioms StableHLO.Intervention.isolate
#print axioms StableHLO.Binary32.magnitude_strict
#print axioms StableHLO.Binary32.Inside.nearest
#print axioms StableHLO.Binary32.Sample.correct
#print axioms StableHLO.Binary32.NearestEven.midpoint
#print axioms StableHLO.Binary32.RoundedSum.unique
#print axioms StableHLO.Binary32.Cancellation.schedules

#print axioms StableHLO.Gather.order_perm
#print axioms StableHLO.Gather.affine_eq
#print axioms StableHLO.Gather.preserved
#print axioms StableHLO.Gather.Request.verify_spec
#print axioms StableHLO.Gather.Request.Packed.in_bounds
#print axioms StableHLO.Gather.Request.correct
#print axioms StableHLO.Gather.Request.mismatch
#print axioms StableHLO.Gather.Request.Mismatch.machine
#print axioms StableHLO.Gather.Request.wrong_total
#print axioms StableHLO.Gather.Lanes.safe_iff
#print axioms StableHLO.Gather.Lanes.witness
#print axioms StableHLO.Gather.Request.scan_iff
#print axioms StableHLO.Gather.Request.RowsFit.in_bounds
#print axioms StableHLO.Gather.Request.guarded
#print axioms StableHLO.Gather.Narrow.exact
#print axioms StableHLO.Gather.Narrow.clean_eq
#print axioms StableHLO.Gather.Request.lowered
#print axioms StableHLO.Gather.Census.decode_eq
#print axioms StableHLO.Gather.Census.affine_decode
#print axioms StableHLO.Gather.Census.complete
#print axioms StableHLO.Gather.Census.exact_iff
#print axioms StableHLO.Gather.Census.measured
#print axioms StableHLO.Gather.Census.scan_iff
#print axioms StableHLO.Gather.Request.counted

#print axioms StableHLO.DivMul.truncation
#print axioms StableHLO.DivMul.preserve
#print axioms StableHLO.DivMul.rejected
#print axioms StableHLO.Binary32.Reciprocal.Window.rounded
#print axioms StableHLO.Binary32.Reciprocal.Rounded.flip
#print axioms StableHLO.Binary32.Reciprocal.Code.nearest
#print axioms StableHLO.Binary32.Reciprocal.Sample.correct
#print axioms StableHLO.Projection.activation_delta
#print axioms StableHLO.Projection.weight_delta

#print axioms StableHLO.Profile.Request.iff_probes
#print axioms StableHLO.Profile.Request.inputs
#print axioms StableHLO.Profile.Request.reject
#print axioms StableHLO.Profile.Exported.guard_iff
#print axioms StableHLO.Profile.Request.safe_iff_runs
#print axioms StableHLO.Profile.Request.iff_executes
#print axioms StableHLO.Profile.Request.same_reads

#print axioms StableHLO.Window.Axis.guard_iff
#print axioms StableHLO.Window.Plan.guard_iff
#print axioms StableHLO.Window.Plan.specialize_iff
#print axioms StableHLO.Window.signed32_exact
#print axioms StableHLO.Window.Plan.machine
#print axioms StableHLO.Window.Plan.probe_iff
#print axioms StableHLO.Window.Origin.code_injective
#print axioms StableHLO.Window.Plan.in_bounds
#print axioms StableHLO.Window.Plan.provenance
#print axioms StableHLO.Window.sound
#print axioms StableHLO.Window.inequivalent
#print axioms StableHLO.Window.least

open Lean Elab Command

/- Check the transitive axioms of all library theorems (including private
helpers and generated lemmas). An additional axiom fails the build. -/
run_cmd do
  let env ← getEnv
  let allowed := [``propext, ``Classical.choice, ``Quot.sound]
  let mut count : Nat := 0
  for (name, info) in env.constants do
    unless info.isTheorem || info.isAxiom do continue
    let some idx := env.getModuleIdxFor? name | continue
    unless (`StableHLO).isPrefixOf env.header.moduleNames[idx.toNat]! do continue
    if info.isAxiom then throwError "library declares axiom {name}"
    let deps ← liftCoreM (collectAxioms name)
    for dep in deps do
      unless allowed.contains dep do throwError "unexpected dependency {dep} in {name}"
    count := count + 1
  if count == 0 then throwError "library was not audited"
  logInfo m!"Checked dependencies of {count} library theorem declarations (including generated lemmas)."
