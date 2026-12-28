"""Validate the exact MLIR a rewrite would print, then replay its Lean theorem."""

import json
import re
import subprocess

from check_mlir import CHECKER, ROOT, request, require


def checked_pair(before: str, after: str, limit: int):
    """Return status, report, accepted MLIR and certificate. Refusals return neither."""
    require(CHECKER.is_file(), "run 'lake build' first")
    require(limit >= 0, "the scan limit must be nonnegative")
    # Reparse both texts. No axis map or plan from the candidate builder is
    # reused as evidence of the transformation it actually performed.
    pair = request(before, after)
    if pair.get("kind") == "dot_general":
        status, theorem = "same_inputs", "SameInputs"
    else:
        status, theorem = "equivalent", "Equivalent"
    payload = json.dumps(pair)

    def run_checker(*options):
        return subprocess.run(
            [CHECKER, *options, "--limit", str(limit), "-"], cwd=ROOT,
            input=payload, text=True, capture_output=True, timeout=60,
        )

    run = run_checker()
    report = json.loads(run.stdout)
    if run.returncode != 0:
        require(run.returncode in (1, 2, 3), f"validator failed: {run.stderr}")
        return run.returncode, report, None, None
    require(report.get("status") == status, f"expected a positive {status} result")
    proof = run_checker("--emit-lean")
    require(proof.returncode == 0, "the validator did not emit a certificate")
    replay(proof.stdout, theorem)
    return 0, {**report, "kernel_replay": True}, after, proof.stdout


def replay(proof: str, theorem: str):
    """Require kernel success and only the library's permitted axioms."""
    require(f"theorem checked : rewrite.{theorem} :=" in proof,
            "the validator did not emit a positive certificate")
    require_kernel(proof, "checked")


def require_kernel(proof: str, name: str):
    """Replay one generated statement and check the named theorem's dependencies."""
    kernel = subprocess.run(
        ["lake", "env", "lean", "-DwarningAsError=true", "--stdin"],
        input=proof, cwd=ROOT, text=True, capture_output=True, timeout=120,
    )
    axioms = re.fullmatch(rf"'{re.escape(name)}' depends on axioms: \[([^\]]+)\]", kernel.stdout.strip())
    require(kernel.returncode == 0 and not kernel.stderr.strip() and axioms and
            set(axioms[1].split(", ")) <= {"propext", "Classical.choice", "Quot.sound"},
            f"kernel replay failed: {kernel.stdout[:1000]} {kernel.stderr[:1000]}")
