"""Optional CPU lowering diagnostic for adjacent, saturating 16-bit partial sums."""

import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from check_mlir import CHECKER, ROOT, require
from proof_gate import require_kernel


def native(request, mode, bank):
    with tempfile.TemporaryDirectory() as tmp:
        spec, weights = Path(tmp) / "plan.json", Path(tmp) / "bank.bin"
        spec.write_text(json.dumps(request))
        weights.write_bytes(bank.tobytes())
        result = subprocess.run([CHECKER, "--pack-pairs", spec, mode, weights], cwd=ROOT,
                                capture_output=True, timeout=120)
    require(result.returncode in (0, 1) and not result.stderr, "native pair check failed")
    ok = result.returncode == 0
    require(json.loads(result.stdout) == {"accepted": ok, "lanes": mode, "pairs": bank.size // 2},
            "unexpected pair verdict")
    return ok


def audit(plan, bank, mode):
    """Cross-check the fast Lean test via actual products at the four corners."""
    require(mode in ("raw", "centered"), "unknown lane interpretation")
    spec = plan.spec
    require(bank.shape == (spec.total, spec.depth) and bank.dtype == np.int8, "wrong pair check ABI")
    require(spec.depth % 2 == 0, "pair guard requires an even K")
    ok = native(plan.request, mode, bank)
    shift = 128 if mode == "centered" else 0
    unsafe = rows = 0
    first = None
    for start in range(0, spec.total, 256):
        chunk = bank[start:start+256].astype(np.int32)
        lo, hi = chunk * (-shift), chunk * (255-shift)
        lower, upper = np.minimum(lo, hi), np.maximum(lo, hi)
        bad = ((lower[:, ::2] + lower[:, 1::2] < -32768) |
               (upper[:, ::2] + upper[:, 1::2] > 32767))
        rows += int(np.count_nonzero(bad.any(axis=1)))
        count = int(np.count_nonzero(bad))
        unsafe += count
        if count and first is None:
            index, pair = map(int, np.unravel_index(bad.argmax(), bad.shape))
            row, k = start + index, 2 * pair
            port = max(i for i, col in enumerate(spec.starts) if col <= row)
            weights = bank[row, k:k+2].tolist()
            probe = 0 if mode == "centered" else 255
            exact = (probe - shift) * sum(weights)
            clipped = max(-32768, min(32767, exact))
            require(clipped != exact, "pair witness did not clip")
            first = {"row": row, "port": port, "channel": row - spec.starts[port], "k": k,
                     "weights": weights, "u8": [probe, probe], "exact": exact, "saturated": clipped}
    require(ok == (unsafe == 0), "Lean and independent endpoint tests disagree")
    return {"lanes": mode, "native_accepted": ok, "pairs": bank.size // 2,
            "unsafe_pairs": unsafe, "affected_rows": rows, "first": first}


def counterexample(report):
    mode = report["lanes"]
    a, b = report["first"]["weights"]
    text = f"""import StableHLO.GatherPair
open StableHLO.Gather

theorem checked : ¬ Lanes.Fits (Lanes.pair .{mode} ({a}) ({b})
    Lanes.{mode}.probe Lanes.{mode}.probe) :=
  Lanes.witness .{mode} ({a}) ({b}) (by decide +kernel)

#print axioms checked
"""
    require_kernel(text, "checked")
    return text
