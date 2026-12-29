#!/usr/bin/env python3
"""Check signed dynamic window deployment and replay a bound Lean certificate."""

import argparse
from hashlib import sha256
import json
from math import prod
from pathlib import Path
import subprocess
import sys

from window_ir import recognize

ROOT = Path(__file__).resolve().parents[1]
AXES = ("write_row", "write_col", "read_row", "read_col")
PORTS = ("cache", "view")
LIMIT = 128 * 1024


def distinct(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def fields(obj, *keys):
    if type(obj) is not dict or set(obj) != set(keys):
        raise ValueError(f"expected fields {keys}")


def vector(values, length):
    if type(values) is not list or len(values) != length:
        raise ValueError(f"expected {length} elements")
    if any(type(n) is not int or not -(2**31) <= n < 2**31 for n in values):
        raise ValueError("expected signed i32 values")


def matrix(values):
    if type(values) is not list or not values or type(values[0]) is not list:
        raise ValueError("expected nonempty i32 matrix")
    shape = len(values), len(values[0])
    if not 1 <= prod(shape) <= 64:
        raise ValueError("expected 1 to 64 cells per matrix")
    for row in values:
        vector(row, shape[1])
    return shape


def parse(raw):
    obj = json.loads(raw.decode("utf-8"), object_pairs_hook=distinct)
    fields(obj, "format", "backend", "jax", "jaxlib", "intervals", "starts",
           "original", "patch", "source", "target")
    if (obj["format"], obj["backend"], obj["jax"], obj["jaxlib"]) != (
            "jax-window-v1", "cpu", "0.8.2", "0.8.2"):
        raise ValueError("unsupported runtime or format")
    vector(obj["starts"], 4)
    intervals = obj["intervals"]
    if type(intervals) is not list or len(intervals) != 4:
        raise ValueError("expected four signed intervals")
    for bounds, i in zip(intervals, obj["starts"]):
        vector(bounds, 2)
        if not bounds[0] <= i <= bounds[1]:
            raise ValueError("measured start outside the deployment profile")

    size, patch = matrix(obj["original"]), matrix(obj["patch"])
    view = None
    for side in (obj["source"], obj["target"]):
        fields(side, "stablehlo", "words", "probe")
        for outputs in (side["words"], side["probe"]):
            fields(outputs, *PORTS)
            if matrix(outputs["cache"]) != size:
                raise ValueError("cache extent mismatch")
            extent = matrix(outputs["view"])
            if view is not None and view != extent:
                raise ValueError("view extent mismatch")
            view = extent
    for shape in (patch, view):
        if any(w > n for w, n in zip(shape, size)):
            raise ValueError("window must fit in the cache")
    shapes = size, patch, view
    wrap = recognize(obj["source"]["stablehlo"], obj["target"]["stablehlo"], *shapes)
    return obj, shapes, wrap


def origins(shapes, starts, wrap):
    """Build source IDs by overwriting row slices, then crop for the second output."""
    size, patch, view = shapes
    offsets = []
    for n, w, i, keep in zip(size * 2, patch + view, starts, wrap):
        shifted = i + n if keep and i < 0 else i
        offsets.append(min(max(shifted, 0), n - w))
    u, v, s, t = offsets
    cache = [list(range(r * size[1], (r + 1) * size[1])) for r in range(size[0])]
    for r in range(patch[0]):
        first = prod(size) + r * patch[1]
        cache[u + r][v:v + patch[1]] = range(first, first + patch[1])
    cropped = [row[t:t + view[1]] for row in cache[s:s + view[0]]]
    return offsets, dict(cache=cache, view=cropped)


def differences(left, right):
    for port in PORTS:
        for i, (row, other) in enumerate(zip(left[port], right[port])):
            for j, (a, b) in enumerate(zip(row, other)):
                if a != b:
                    yield dict(port=port, index=[i, j], expected=a, actual=b)


def minimum(shapes, intervals):
    """Which negative-index corrections are required anywhere on the permitted grid?"""
    return tuple(w < n and lo < 0 and -n < hi
                 for n, w, (lo, hi) in zip(shapes[0] * 2, shapes[1] + shapes[2], intervals))


def witness(shapes, starts, wrap, intervals):
    """Prefer a live divergence. Otherwise choose an unsafe interior point."""
    source = (True,) * 4
    trial = starts.copy()
    src, a = origins(shapes, trial, source)
    dst, b = origins(shapes, trial, wrap)
    if src == dst:
        needed = minimum(shapes, intervals)
        missing = [i for i in range(4) if needed[i] and not wrap[i]]
        if not missing:
            return None
        i = missing[0]
        trial[i] = min(intervals[i][1], -1)
        src, a = origins(shapes, trial, source)
        dst, b = origins(shapes, trial, wrap)
    first = next(axis for axis, x, y in zip(AXES, src, dst) if x != y)
    return dict(starts=trial, axis=first, source_offsets=src, target_offsets=dst,
                **next(differences(a, b)))


def diagnose(obj, shapes, wrap):
    starts = obj["starts"]
    values = [v for field in ("original", "patch") for row in obj[field] for v in row]
    src, dst = obj["source"], obj["target"]
    report = dict(words=prod(shapes[0]) + prod(shapes[2]),
                  word_mismatches=sum(1 for _ in differences(src["words"], dst["words"])),
                  origin_mismatches=sum(1 for _ in differences(src["probe"], dst["probe"])),
                  start_tuples=prod(hi - lo + 1 for lo, hi in obj["intervals"]), wrap=wrap)
    for name, config in (("source", (True,) * 4), ("target", wrap)):
        offsets, probe = origins(shapes, starts, config)
        report[name + "_offsets"] = offsets
        words = {k: [[values[i] for i in row] for row in m] for k, m in probe.items()}
        for field, expected in (("words", words), ("probe", probe)):
            fault = next(differences(expected, obj[name][field]), None)
            if fault:
                return dict(report, accepted=False, error="observation_mismatch",
                            detail=dict(side=name, run=field, **fault))
    fault = witness(shapes, starts, wrap, obj["intervals"])
    if fault:
        return dict(report, accepted=False, error="negative_start", detail=fault)
    return dict(report, accepted=True)


def record(*parts):
    return "⟨" + ", ".join(str(x) for x in parts) + "⟩"


def observation(side):
    def output(field):
        return record(*(side[field][port] for port in PORTS))
    return record(output("words"), output("probe"))


def certificate(raw):
    """Only fixed tokens, bounded integers and the hex digest enter Lean source."""
    obj, shapes, wrap = parse(raw)
    report = diagnose(obj, shapes, wrap)
    report["input_sha256"] = sha256(raw).hexdigest()
    axes = [record(lo, hi, str(keep).lower()) for (lo, hi), keep in zip(obj["intervals"], wrap)]
    plan = record(*(record(*sh) for sh in shapes), *axes)
    lines = [
        "import StableHLO.Window",
        f"-- input-sha256 {report['input_sha256']}",
        "namespace WindowReplay",
        "open StableHLO.Window",
        "set_option maxHeartbeats 16000000",
        "set_option maxRecDepth 64000",
        "",
        "def sample : Record :=",
        f"  ⟨{plan},",
        f"   {record(*obj['starts'])}, {obj['original']}, {obj['patch']},",
        f"   {observation(obj['source'])},",
        f"   {observation(obj['target'])}⟩",
        "",
    ]
    if report["accepted"]:
        lines += ["theorem checked : check sample = true := by decide +kernel",
                  "theorem result : Correct sample := StableHLO.Window.sound checked"]
        if wrap == minimum(shapes, obj["intervals"]):
            lines += ["theorem optimal : sample.plan.Least := least result (by decide +kernel)"]
    else:
        lines += ["theorem rejected : check sample = false := by decide +kernel"]
        if report["error"] == "negative_start":
            fault = report["detail"]
            start, index = record(*fault["starts"]), record(*fault["index"])
            port = "." + fault["port"]
            lines += [
                "theorem replayed : sample.replay = true := by decide +kernel",
                "theorem mismatch : ¬sample.plan.Equivalent := inequivalent replayed rejected",
                f"theorem differing : sample.plan.Disagrees {start} {port} {index} := by decide +kernel",
                "theorem codes :",
                f"    ((sample.plan.reference {start} Origin.original Origin.patch).port {port}",
                f"      {index}).code sample.plan = {fault['expected']} ∧",
                f"    ((sample.plan.deployed {start} Origin.original Origin.patch).port {port}",
                f"      {index}).code sample.plan = {fault['actual']} := by decide +kernel",
            ]
            if not report["word_mismatches"] and report["origin_mismatches"]:
                lines += ["theorem masked : sample.source.words = sample.target.words ∧",
                          "    sample.source.probe ≠ sample.target.probe := by decide +kernel"]
        else:
            lines += ["theorem inconsistent : sample.replay = false := by decide +kernel"]
    lines += ["end WindowReplay", ""]
    return report, "\n".join(lines).encode("utf-8")


def replay(cert):
    checked = subprocess.run(
        ["lake", "env", "lean", "--trust=0", "-s64000", "-DwarningAsError=true", "--stdin"],
        cwd=ROOT, input=cert, capture_output=True, timeout=120)
    if checked.returncode or checked.stdout or checked.stderr:
        log = (checked.stdout + checked.stderr).decode("utf-8", "replace")
        raise ValueError(f"Lean kernel replay failed: {log[:1500]}")


def read_input(path):
    with path.open("rb") as f:
        raw = f.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError("input exceeds 128 KiB")
    return raw


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("input", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", type=Path, help="write a fresh Lean proof after kernel replay")
    mode.add_argument("--verify", type=Path, help="match proof bytes before replaying trusted output")
    args = parser.parse_args()
    try:
        report, proof = certificate(read_input(args.input))
        if args.verify is not None:
            with args.verify.open("rb") as candidate:
                if candidate.read(len(proof) + 1) != proof:
                    raise ValueError("certificate mismatch")
        replay(proof)
        if args.write is not None:
            with args.write.open("xb") as out:
                out.write(proof)
    except (OSError, ValueError, RecursionError, subprocess.SubprocessError) as exc:
        print(f"check_window: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True))
    return 0 if report["accepted"] else 1


if __name__ == "__main__":
    sys.exit(main())
