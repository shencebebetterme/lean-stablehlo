"""Differential test against shape assertions and actual exported CPU calls."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from check_profile import certify, parse  # noqa: E402
from profile_export import make_export, read_export  # noqa: E402


def main():
    fixture = ROOT / "examples/profile"
    path = fixture / "export.mlir"
    source, _, _, target = parse(fixture / "aligned.json", path)
    model = make_export(*source)
    bias = np.arange(4, dtype=np.float32).reshape(1, 1, 4)
    passed = rejected = 0
    proofs = ["import StableHLO.Profile", "open StableHLO.Profile"]
    for b in range(5):
        for w in range(4, 25):
            x = np.arange(b * w, dtype=np.float32).reshape(b, w)
            code, report, cert = certify(source, (b, 1, 0), (w, 1, 0), target)
            # Replay all 105 concrete shape judgments in one Lean process.
            name = f"Case{b}_{w}"
            proofs.extend([f"namespace {name}", cert[cert.index('def request'):], f"end {name}"])
            try:
                y = np.asarray(model.call(x, bias))
            except ValueError as exc:
                assert code == 1 and "Input shapes do not match" in str(exc), (b, w, exc)
                rejected += 1
            else:
                assert code == 0, (b, w, report)
                np.testing.assert_array_equal(y, x[:, :8].reshape(b, 2, 4) + bias)
                passed += 1
    assert (passed, rejected) == (12, 93)
    subprocess.run(["lake", "env", "lean", "-DwarningAsError=true", "--stdin"],
                   text=True, input="\n".join(proofs), check=True, cwd=ROOT)
    for name, code in (("aligned", 0), ("dense", 1)):
        proc = subprocess.run([sys.executable, "tools/check_profile.py", "--mlir", path,
                               fixture / f"{name}.json"], text=True, capture_output=True, cwd=ROOT)
        assert proc.returncode == code, proc.stderr
        assert json.loads(proc.stdout)["mlir_checked"]
    with tempfile.TemporaryDirectory() as tmp:
        other = Path(tmp) / "other.mlir"
        params = (6, 3, 9, 8, 1, 2)
        other.write_text(make_export(*params).mlir_module())
        assert read_export(other) == params
        for before, after in (("compare  GE", "compare  LE"),
                              ("stablehlo.add %", "stablehlo.subtract %")):
            text = path.read_text()
            assert before in text
            other.write_text(text.replace(before, after, 1))
            try:
                read_export(other)
            except ValueError as exc:
                assert "unsupported module" in str(exc), exc
            else:
                raise AssertionError(f"accepted mutated graph {before}")
    print(f"JAX dynamic shapes: {passed} exact CPU outputs, {rejected} guard failures")


if __name__ == "__main__":
    main()
