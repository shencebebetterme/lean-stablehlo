#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
if (( $# > 1 )) || [[ ${1:-} != "" && ${1:-} != --all ]]; then
    printf 'Usage: %s [--all]\n' "$0" >&2
    exit 2
fi
export LEAN_NUM_THREADS="${LEAN_NUM_THREADS:-4}"
lake build
lake env lean -DwarningAsError=true tests/Audit.lean
lake env lean -DwarningAsError=true tests/Examples.lean
lake env lean -DwarningAsError=true tests/Reduction.lean
lake env lean -DwarningAsError=true tests/QKV.lean
lake env lean -DwarningAsError=true tests/GQA.lean
lake env lean -DwarningAsError=true tests/Gather.lean
lake env lean -DwarningAsError=true tests/Census.lean
lake env lean -DwarningAsError=true examples/census/Intervention.lean
lake env lean -DwarningAsError=true examples/gather/Saturation.lean
lake env lean -DwarningAsError=true tests/Reciprocal.lean
for module in Small Weights Activation Byte; do
    lake env lean -DwarningAsError=true "examples/reciprocal/$module.lean"
done
lake env leanchecker StableHLO
python3 tests/test_cli.py
python3 tests/test_profile.py
python3 -S tests/test_window.py
if [[ ${1:-} == --all ]]; then
    export JAX_PLATFORMS=cpu
    python3 tests/profile_differential.py
    python3 tests/window_differential.py
    python3 tests/test_mlir.py
    python3 tests/test_fold.py
    python3 tests/test_fuse.py
    python3 tests/test_reduce.py
    python3 tests/test_conv.py
    python3 tests/test_qkv.py
    python3 tests/test_gqa.py
    python3 tests/test_attention.py
    python3 tests/test_gather.py
    python3 tests/test_census.py
    python3 tests/differential.py
    python3 tests/dot_differential.py
    python3 tools/replay_qkt.py
    python3 tools/replay_mask.py
    python3 tools/replay_reduce.py --all
    python3 tools/replay_conv.py
    python3 tools/replay_qkv.py
    python3 tools/replay_gqa.py
    python3 tools/replay_gather.py
    python3 tools/replay_census.py
    python3 tools/replay_divmul.py
fi
