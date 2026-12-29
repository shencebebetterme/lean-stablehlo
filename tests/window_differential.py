"""Recapture both graphs. Sweep the deployed ranges and challenge all sixteen sign policies."""

from itertools import product
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "examples/window"
sys.path.insert(0, str(ROOT / "tools"))
from capture_window import (  # noqa: E402
    capture, compile_cpu, interpret, ir, lower, make_ir_context,
)
from check_window import certificate, parse, replay  # noqa: E402
from window_ir import recognize  # noqa: E402

ALL = (True,) * 4
MASKS = list(product((True, False), repeat=4))


def numpy_window(original, patch, view, starts, mask):
    # Independent NumPy oracle. Index the row/column slices of the untransposed tensor.
    indices = []
    for value, allow, n, width in zip(starts, mask, original.shape * 2, patch.shape + view, strict=True):
        if allow and value < 0:
            value += n
        first = sorted((0, value, n - width))[1]
        indices.append(slice(first, first + width))
    updated = original.copy()
    updated[tuple(indices[:2])] = patch
    return updated, updated[tuple(indices[2:])]


def compare(left, right):
    return all(a.dtype == b.dtype and np.array_equal(a, b) for a, b in zip(left, right, strict=True))


def check_grid(raw):
    data, (size, patch, view), wrap = parse(raw)
    source = compile_cpu(data["source"]["stablehlo"])
    target = compile_cpu(data["target"]["stablehlo"])
    original, block = (np.array(data[key], np.int32) for key in ("original", "patch"))
    ids = np.arange(original.size + block.size, dtype=np.int32)
    inputs = [(original, block), (ids[:original.size].reshape(size), ids[original.size:].reshape(patch))]
    axes = [range(lo, hi + 1) for lo, hi in data["intervals"]]
    total = mismatched = masked = 0
    for starts in product(*axes):
        scalars = [np.array(v, np.int32) for v in starts]
        answers = []
        for x, y in inputs:
            a, b = source(x, y, *scalars), target(x, y, *scalars)
            assert compare(a, numpy_window(x, y, view, starts, ALL)), (starts, "source")
            assert compare(b, numpy_window(x, y, view, starts, wrap)), (starts, "target")
            answers.append(compare(a, b))
        words_equal, ids_equal = answers
        assert not ids_equal or words_equal
        total += 1
        mismatched += not ids_equal
        masked += not ids_equal and words_equal
    report, _ = certificate(raw)
    assert report["accepted"] == (mismatched == 0)
    assert report["start_tuples"] == total
    return total, mismatched, masked


def recapture():
    expected = {"wrapped": (4320, 0, 0), "saturated": (3240, 0, 0), "omitted": (4320, 2592, 1944)}
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "fresh"
        cmd = [sys.executable, "tools/capture_window.py", "--out", str(out)]
        subprocess.run(cmd, cwd=ROOT, capture_output=True, check=True)
        assert subprocess.run(cmd, cwd=ROOT, capture_output=True).returncode == 2
        assert sorted(path.stem for path in out.iterdir()) == sorted(expected)
        for name, counts in expected.items():
            data = (out / f"{name}.json").read_bytes()
            assert data == (FIX / f"{name}.json").read_bytes(), f"JAX capture changed for {name}"
            comparisons = check_grid(data)
            assert comparisons == counts, (name, comparisons)
            print(name, "start tuples / ID divergences / hidden by payloads:", *comparisons)


def repaired():
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("wrapped", "omitted", "saturated"):
            out = Path(tmp) / name
            run = subprocess.run([sys.executable, "tools/capture_window.py", "--out", str(out),
                                  "--specialize", FIX / f"{name}.json"], cwd=ROOT,
                                 capture_output=True, check=True)
            result = json.loads(run.stdout)
            assert result["after"] == ([False] * 4 if name == "saturated" else [True, False, True, True])
            fresh = out / "specialized.json"
            proof = out / "specialized.lean"
            assert b"theorem optimal" in proof.read_bytes()
            subprocess.run([sys.executable, "-S", "tools/check_window.py", fresh, "--verify", proof],
                           cwd=ROOT, check=True, capture_output=True)
        saturated = Path(tmp) / "saturated" / "specialized.json"
        assert saturated.read_bytes() == (FIX / "saturated.json").read_bytes()
        candidate = (Path(tmp) / "omitted" / "specialized.json").read_bytes()
        assert candidate == (Path(tmp) / "wrapped" / "specialized.json").read_bytes()
        assert check_grid(candidate) == (4320, 0, 0)
        obj = json.loads(candidate)
        obj["source"]["words"]["cache"][0][0] += 1
        bad = Path(tmp) / "bad.json"
        bad.write_text(json.dumps(obj))
        out = Path(tmp) / "rejected"
        proc = subprocess.run([sys.executable, "tools/capture_window.py", "--out", str(out),
                               "--specialize", bad], cwd=ROOT, capture_output=True)
        assert proc.returncode == 2 and b"inconsistent observation" in proc.stderr
        assert not any(out.iterdir())


def edge_cases():
    checked = 0
    for size, patch, view in [((5, 4), (2, 1), (4, 3)), ((4, 3), (4, 2), (1, 3))]:
        sizes = size, patch, view
        source = lower(*sizes)
        x = np.arange(np.prod(size), dtype=np.int32).reshape(size)
        y = np.arange(-np.prod(patch), 0, dtype=np.int32).reshape(patch)
        axes = []
        for n, width in zip(size * 2, patch + view, strict=True):
            axes.append([-(2**31), -n - 1, -n, 1 - n, -1, 0, n - width,
                         n - width + 1, n, n + 1, 2**31 - 1])
        for mask in [None, *MASKS]:
            module = lower(*sizes, mask)
            if mask is not None:
                assert recognize(source, module, *sizes) == mask
            cpu = compile_cpu(module)
            for k in range(11):
                starts = [axis[(k + 3 * i) % 11] for i, axis in enumerate(axes)]
                args = [x, y, *(np.array(i, np.int32) for i in starts)]
                expected = numpy_window(x, y, view, starts, mask if mask is not None else ALL)
                assert compare(cpu(*args), expected), (sizes, mask, starts)
                assert compare(interpret(module, *args), expected), (sizes, mask, starts)
                checked += 1
    assert checked == 374
    return checked


def latent_failures():
    """Every measured run agrees. Use the *returned* counterexamples as live starts."""
    x = np.arange(20, dtype=np.int32).reshape(4, 5)
    y = np.arange(20, 26, dtype=np.int32).reshape(2, 3)
    view = (3, 2)
    proofs = ["import StableHLO.Window"]
    mismatches = 0
    for i, mask in enumerate(MASKS):
        obj = capture(x, y, view, [1, 1, 1, 1], [[-(2**31), 2**31 - 1]] * 4, mask)
        report, proof = certificate(json.dumps(obj).encode())
        assert report["start_tuples"] == 2**128
        assert report["word_mismatches"] == report["origin_mismatches"] == 0
        assert report["accepted"] == all(mask)
        proofs.extend([f"namespace Mask{i}", proof.decode().split("\n", 1)[1], f"end Mask{i}"])
        if not report["accepted"]:
            fault = report["detail"]
            port = 0 if fault["port"] == "cache" else 1
            index = tuple(fault["index"])
            args = [x, y, *(np.array(j, np.int32) for j in fault["starts"])]
            assert fault["expected"] != fault["actual"]
            for side, value in (("source", fault["expected"]), ("target", fault["actual"])):
                module = obj[side]["stablehlo"]
                assert compile_cpu(module)(*args)[port][index] == value
                assert interpret(module, *args)[port][index] == value
            mismatches += 1
    replay("\n".join(proofs).encode())
    assert mismatches == 15
    return mismatches


def varied_shapes():
    """Replay real observations with varying extents, words, policies and intervals."""
    rng = random.Random(20261229)

    def matrix(rows, cols):
        return [[rng.randint(-(2**31), 2**31 - 1) for _ in range(cols)] for _ in range(rows)]

    def offsets(n, w, lo, hi, keep):
        for j in range(lo, hi + 1):
            effective = j + n if j < 0 and keep else j
            yield sorted((0, effective, n - w))[1]

    limits = [(1, 1), (1, 64), (64, 1), (8, 8)]
    proofs = ["import StableHLO.Window"]
    accepted = 0
    for i in range(36):
        size = limits[i] if i < len(limits) else (rng.randint(1, 8), rng.randint(1, 8))
        patch = tuple(rng.randint(1, n) for n in size)
        view = tuple(rng.randint(1, n) for n in size)
        spans = [sorted([rng.randint(-n - 1, n), rng.randint(-n, n + 2)]) for n in size * 2]
        starts = [rng.randint(lo, hi) for lo, hi in spans]
        mask = tuple(bool(rng.getrandbits(1)) for _ in range(4))
        expected = all(list(offsets(n, w, lo, hi, True)) == list(offsets(n, w, lo, hi, keep))
                       for n, w, (lo, hi), keep in zip(size * 2, patch + view, spans, mask, strict=True))
        obj = capture(matrix(*size), matrix(*patch), view, starts, spans, mask)
        report, proof = certificate(json.dumps(obj).encode())
        assert report["accepted"] == expected and report.get("error") in (None, "negative_start")
        accepted += expected
        proofs.extend([f"namespace Case{i}", proof.decode().split("\n", 1)[1], f"end Case{i}"])
        if i % 6 == 5:
            replay("\n".join(proofs).encode())
            proofs = ["import StableHLO.Window"]
    assert accepted == 15
    return accepted, 36 - accepted


def mutations():
    """Keep valid IR while changing constants, comparisons, operands or read/write dataflow."""
    data = json.loads((FIX / "wrapped.json").read_bytes())
    changes = [
        ("source", "compare  LT", "compare  LE"),
        ("source", "dense<4>", "dense<3>"),
        ("source", "stablehlo.add %arg2", "stablehlo.add %arg3"),
        ("source", "select %0, %1, %arg2", "select %0, %arg2, %1"),
        ("source", "slice %6, %9, %12", "slice %arg0, %9, %12"),
        ("source", "return %6,", "return %arg0,"),
        ("target", "maximum %2", "minimum %2"),
        ("target", "compare  LT", "compare  GT"),
        ("target", "dense<5>", "dense<4>"),
        ("target", "%16, %17, %7, %3", "%16, %17, %3, %7"),
        ("target", "slice %18, %15, %11", "slice %18, %11, %15"),
        ("target", "transpose %18,", "transpose %16,"),
    ]
    with make_ir_context(), ir.Location.unknown():
        for side, old, new in changes:
            before = data[side]["stablehlo"]
            assert old in before
            altered = before.replace(old, new, 1)
            assert ir.Module.parse(altered).operation.verify()
            data[side]["stablehlo"] = altered
            try:
                parse(json.dumps(data).encode())
            except ValueError as exc:
                assert "unsupported " + side + " StableHLO" in str(exc)
            else:
                raise AssertionError(f"matched mutation: {old}")
            data[side]["stablehlo"] = before
    return len(changes)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions must be enabled for the differential checks")
    recapture()
    repaired()
    print("Least policy repaired all 4,320 tuples with three signed corrections")
    print("XLA CPU / StableHLO interpreter / NumPy edge cases:", edge_cases())
    print("Live counterexamples after coincident measurements:", latent_failures())
    print("Additional CPU recordings accepted / refused:", *varied_shapes())
    print("Valid-IR mutations refused:", mutations())
