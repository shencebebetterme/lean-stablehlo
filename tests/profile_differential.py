"""Differential test against shape assertions and actual exported CPU calls."""

from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "examples/profile"
sys.path.insert(0, str(ROOT / "tools"))
from check_profile import certify, parse  # noqa: E402
from profile_export import make_export, read_export  # noqa: E402


def exercise(model, params, cases, proofs):
    block, bias_width, rows = params[3:]
    bias = (7 + np.arange(bias_width, dtype=np.float32)).reshape(1, 1, bias_width)
    passed = rejected = 0
    for b, w in cases:
        x = np.arange(b * w, dtype=np.float32).reshape(b, w)
        code, report, cert = certify(params, (b, 1, 0), (w, 1, 0), params[3:])
        name = f"Case{block}_{b}_{w}"
        proofs.extend([f"namespace {name}", cert[cert.index('def request'):], f"end {name}"])
        try:
            y = np.asarray(model.call(x, bias))
        except ValueError as exc:
            assert code == 1 and "Input shapes do not match" in str(exc), (b, w, exc)
            rejected += 1
        else:
            assert code == 0, (b, w, report)
            direct = x[:, :rows * block].reshape(b, rows, block) + bias
            np.testing.assert_array_equal(y, direct, strict=True)
            passed += 1
    return passed, rejected


def check_mutations(mlir):
    # Keep the diagnostic intact while changing SSA. Also test a forged
    # diagnostic with the original computation and an extra assertion.
    assertion = next(line for line in mlir.splitlines(keepends=True)
                     if b"@shape_assertion(%19," in line)
    mutations = [
        (b"compare  GE", b"compare  LE"),
        (b"%3#1, %c_3", b"%3#0, %c_3"),
        (b"dense<-2>", b"dense<-3>"),
        (b"symbolic shape constraint b <= 3", b"symbolic shape constraint b <= 4"),
        (b"has_side_effect = true", b"has_side_effect = false"),
        (assertion, b""),
        (assertion, assertion + assertion),
        (b"@_wrapped_jax_export_main(%0, %31#0", b"@_wrapped_jax_export_main(%31#0, %0"),
        (b"stablehlo.divide %arg0", b"stablehlo.multiply %arg0"),
        (b"concatenate %0, %1, %c_2", b"concatenate %1, %0, %c_2"),
        (b"dims = [0, 1, 2]", b"dims = [1, 0, 2]"),
        (b"stablehlo.add %3, %7", b"stablehlo.subtract %3, %7"),
        (b"real_dynamic_slice %8", b"real_dynamic_slice %3"),
        (b"real_dynamic_slice %8, %9,", b"real_dynamic_slice %8, %12,"),
    ]
    for before, after in mutations:
        assert before in mlir
        try:
            read_export(mlir.replace(before, after, 1))
        except ValueError as exc:
            assert "unsupported module" in str(exc), (before, exc)
        else:
            raise AssertionError(f"accepted mutated graph {before}")
    return len(mutations)


def verify_cli(path, name, code, certificate, diagnostic=None):
    proc = subprocess.run(
        [sys.executable, "tools/check_profile.py", "--mlir", path, "--verify-lean",
         certificate, FIX / f"{name}.json"], text=True, capture_output=True, cwd=ROOT)
    assert proc.returncode == code, (proc.stderr, proc.stdout)
    if diagnostic:
        assert diagnostic in proc.stderr and proc.stdout == "", proc
    else:
        report = json.loads(proc.stdout)
        assert report["mlir_checked"] and report["certificate_verified"]
        assert report["mlir_sha256"] == sha256(path.read_bytes()).hexdigest()


def main():
    path = FIX / "export.mlir"
    mlir = path.read_bytes()
    fresh = subprocess.check_output([sys.executable, "tools/profile_export.py"], cwd=ROOT)
    assert fresh == mlir, "JAX export bytes changed, review the fixture and certificates"
    source, _, _, _ = parse((FIX / "aligned.json").read_bytes(), mlir)
    proofs = ["import StableHLO.Profile", "open StableHLO.Profile"]
    baseline = exercise(make_export(*source), source, product(range(5), range(4, 25)), proofs)
    assert baseline == (12, 93)
    extra = [
        ((6, 3, 9, 8, 1, 2), [(1, 24), (6, 72), (0, 24), (1, 23), (1, 25), (1, 80), (7, 24)]),
        ((1, 1, 2, 1, 1, 1), [(0, 1), (1, 0), (1, 1), (1, 2), (1, 3), (2, 1)]),
    ]
    for params, cases in extra:
        model = make_export(*params)
        assert read_export(model.mlir_module().encode()) == params
        assert exercise(model, params, cases, proofs) == (2, len(cases) - 2)
    # Replay all concrete shape judgments in one Lean process.
    subprocess.run(["lake", "env", "lean", "-DwarningAsError=true", "--stdin"],
                   text=True, input="\n".join(proofs), check=True, cwd=ROOT)
    for name, code in (("aligned", 0), ("dense", 1)):
        verify_cli(path, name, code, FIX / f"{name}-mlir.lean")
    verify_cli(path, "aligned", 2, FIX / "aligned.lean", "certificate mismatch")
    with tempfile.TemporaryDirectory() as tmp:
        other = Path(tmp) / "other.mlir"
        other.write_bytes(mlir + b"\n")
        verify_cli(other, "aligned", 2, FIX / "aligned-mlir.lean", "certificate mismatch")
        other.write_text(make_export(max_batch=4).mlir_module())
        verify_cli(other, "aligned", 2, FIX / "aligned-mlir.lean", "source disagrees")
    count = check_mutations(mlir)
    print(f"JAX dynamic shapes: 16 exact CPU outputs, 102 guard failures, {count} mutations refused")


if __name__ == "__main__":
    main()
