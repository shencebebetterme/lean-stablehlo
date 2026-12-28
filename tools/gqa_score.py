"""Create or replay the finite binary32 certificate without model dependencies."""

from fractions import Fraction
import re

import numpy as np

from check_mlir import ROOT, require
from proof_gate import require_kernel


def rounded(x, y):
    """Generate a proof from finite f32 operands. Lean checks nearestness."""
    require(x.ndim == 1 and x.shape == y.shape and x.dtype == y.dtype == np.float32
            and x.size and np.isfinite(x).all() and np.isfinite(y).all(), "expected two finite f32 vectors")
    # Converting each input to binary64 here is exact. The rational sum
    # has no intermediate rounding. The candidate alone is untrusted.
    total = sum(Fraction(float(a)) * Fraction(float(b)) for a, b in zip(x, y, strict=True))
    word = int(np.float32(float(total)).view(np.uint32))
    require(0 < word < 0x7f7fffff, "expected an interior positive binary32 result")
    terms = ",\n    ".join(f"(0x{a:08x}, 0x{b:08x})" for a, b in zip(x.view(np.uint32), y.view(np.uint32), strict=True))
    proof = f"""import StableHLO.Binary32
open StableHLO.Binary32

def score : Sample :=
  ⟨[
    {terms}
  ], {total.numerator}, {total.denominator}, 0x{word:08x}⟩

theorem checked : score.Correct := score.correct (by decide +kernel)

#print axioms checked
"""
    require_kernel(proof, "checked")
    return word, str(total), proof


def sample():
    """Parse data only. Regenerate the entire checked Lean module from the pairs."""
    text = (ROOT / "examples/gqa/score.lean").read_text()
    pairs = re.findall(r"\(0x([0-9a-f]{8}), 0x([0-9a-f]{8})\)", text)
    require(len(pairs) == 64, "expected 64 measured input pairs")
    x, y = np.array([[int(a, 16), int(b, 16)] for a, b in pairs], np.uint32).view(np.float32).T
    nearest, total, proof = rounded(x, y)
    require(text == proof, "stale exact-score certificate")
    return x, y, nearest, total
