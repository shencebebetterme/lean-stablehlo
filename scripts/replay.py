#!/usr/bin/env python3
"""Independently replay public roots and standalone certificates for the model examples."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
MODULE = "StableHLO"
CONFIG = {
    "use_stdin": True,
    "pp_to_stdout": True,
    "permitted_axioms": ["propext", "Quot.sound", "Classical.choice"],
    "unpermitted_axiom_hard_error": True,
    "nat_extension": True,
    "string_extension": True,
    "print_success_message": True,
}


def invoke(*args, stdin=None, stdout=subprocess.PIPE, lean_path=None):
    cmd = ["lake", "env", *args]
    env = None if lean_path is None else {**os.environ, "LEAN_PATH": str(lean_path)}
    result = subprocess.run(cmd, cwd=ROOT, env=env, stdin=stdin, stdout=stdout, stderr=subprocess.PIPE)
    # In Lean 4.35 a misspelled export root can print a panic but exit zero.
    if result.returncode or result.stderr.strip():
        log = result.stderr or result.stdout or b"(no diagnostic)"
        raise SystemExit(f"{args[0]} failed ({result.returncode}): {log.decode(errors='replace')[:2000]}")
    return result.stdout


def confirm(stream, requested):
    """Verify every root is present as a theorem in this exact lean4export stream."""
    meta = json.loads(next(stream))["meta"]
    if meta["format"]["version"] != "3.1.0":
        raise ValueError("unexpected lean4export format")
    missing = {tuple(name.split(".")) for name in requested}
    if not missing or len(missing) != len(requested):
        raise ValueError("expected distinct, nonempty theorem roots")
    components = {0: ()}
    for raw in stream:
        item = json.loads(raw)
        if "in" in item:
            index = item["in"]
            if index in components:
                raise ValueError(f"duplicate name index {index}")
            # Numeric name components are internal. Never conflate them with
            # strings, or the quoted name «a.b» with two separate components.
            path = None
            if "str" in item:
                atom = item["str"]
                parent = components[atom["pre"]]
                if parent is not None:
                    path = (*parent, atom["str"])
            components[index] = path
        if "thm" in item:
            missing.discard(components[item["thm"]["name"]])
    if missing:
        raise ValueError("missing theorem records: " + ", ".join(".".join(t) for t in sorted(missing)))


def verify(directory, module, requested):
    # Export standalone generated modules separately. They reuse the names
    # rewrite and checked, so each stream has its own checked statement.
    with tempfile.TemporaryDirectory() as tmp:
        invoke("lean", "-DwarningAsError=true", "-R", directory, "-o",
               str(Path(tmp) / f"{module}.olean"), f"{directory}/{module}.lean")
        config = Path(tmp) / "nanoda.json"
        config.write_text(json.dumps(CONFIG), encoding="utf-8")
        with tempfile.TemporaryFile() as stream:
            invoke("leanexport", module, "--", *requested, stdout=stream, lean_path=tmp)
            stream.seek(0)
            confirm(stream, requested)
            stream.seek(0)
            result = invoke("nanoda_bin", str(config), stdin=stream).decode()
    match = re.search(r"Checked ([0-9]+) declarations with no errors", result)
    if not match or int(match[1]) < len(requested):
        raise SystemExit(f"Incomplete Nanoda replay for {module}: {result[-1000:]}")
    return match[0]


def replay_profile(module, expected, requested):
    # Never send the supplied profile certificate to Lean. Regenerate from a
    # single JSON snapshot and export only the verified template in isolation.
    fixture = ROOT / "examples/profile"
    result = subprocess.run(
        [sys.executable, "tools/check_profile.py", "--emit-lean", fixture / f"{module}.json"],
        cwd=ROOT, capture_output=True)
    if (result.returncode != expected or result.stderr or
            result.stdout != (fixture / f"{module}.lean").read_bytes()):
        raise SystemExit(f"Profile {module}: certificate mismatch or replay failed: "
                         f"{result.stderr.decode(errors='replace')}")
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / f"{module}.lean").write_bytes(result.stdout)
        return verify(tmp, module, requested)


def replay_window(module, expected, requested):
    # Export only fresh issuer output, even for a signed refusal.
    fixture = ROOT / "examples/window"
    with tempfile.TemporaryDirectory() as tmp:
        proof = Path(tmp) / f"{module}.lean"
        result = subprocess.run(
            [sys.executable, "-S", "tools/check_window.py", fixture / f"{module}.json", "--write", proof],
            cwd=ROOT, capture_output=True)
        if (result.returncode != expected or result.stderr or
                proof.read_bytes() != (fixture / proof.name).read_bytes()):
            raise SystemExit(f"Window {module}: certificate mismatch or replay failed: "
                             f"{result.stderr.decode(errors='replace')}")
        return verify(tmp, module, ["WindowReplay." + name for name in requested])


def main():
    out = invoke("lean", "-DwarningAsError=true", "tests/ReplayRoots.lean")
    roots = sorted(out.decode().splitlines())
    if not roots or any(not name.startswith(MODULE + ".") for name in roots):
        raise SystemExit("expected fully qualified project theorem names")
    # Calibration imports the whole library. Check all library roots in this export.
    result = verify("examples", "Calibration", [*roots, "checked"])
    print(f"{MODULE}: confirmed {len(roots)} theorem records including generated lemmas")
    print("Calibration: confirmed the generated four-shard proof")
    print(f"Nanoda: {result} (including transitive dependencies)")
    for module, expected, requested in (
        ("aligned", 0, ["count", "checked", "operational", "reads"]),
        ("dense", 1, ["count", "witness", "shape", "cause", "checked", "failure", "operational"]),
    ):
        result = replay_profile(module, expected, requested)
        print(f"Profile {module}: {result} (independent export)")
    for module, expected, requested in (
        ("wrapped", 0, ["checked", "result"]),
        ("saturated", 0, ["checked", "result", "optimal"]),
        ("omitted", 1, ["rejected", "replayed", "mismatch", "differing", "codes", "masked"]),
    ):
        result = replay_window(module, expected, requested)
        print(f"Window {module}: {result} (independent export)")
    for module, extra in (("fused", "preserved"), ("swapped", "rejected")):
        result = verify("examples/minilm", module, ["checked", extra])
        print(f"MiniLM {module}: {result} (independent export)")
    for module in ("cache_incremental", "cache_tiled", "product_grouped", "product_tiled",
                   "prefill_grouped", "prefill_tiled", "score"):
        requested = ["checked", "rejected"] if module.endswith("_tiled") else ["checked"]
        result = verify("examples/gqa", module, requested)
        print(f"GQA {module}: {result} (independent export)")
    for module, specific in (
        ("hoist", ["Region0.preserved"]),
        ("grouped", ["Region0.preserved", "Region1.checked", "Region2.checked"]),
        ("tiled", ["Region0.rejected"]),
    ):
        result = verify("examples/attention", module, ["checked", "Region0.checked", *specific])
        print(f"Attention {module}: {result} (independent export)")
    for module, extra in (("hoist", ["Region0.checked", "Region0.preserved"]), ("score", [])):
        result = verify("examples/attention/roundoff", module, ["checked", *extra])
        print(f"Roundoff {module}: {result} (independent export)")
    for module, extra in (("packed", ["guarded"]), ("stale", ["machine"]), ("wrong_sum", []),
                          ("Saturation", ["guards", "saturated"])):
        result = verify("examples/gather", module, ["checked", *extra])
        print(f"Gather {module}: {result} (independent export)")
    for module, extra in (("gate_up", ["guarded"]), ("raw_pair", []), ("stale_output3", ["machine"])):
        result = verify("examples/gather/qwen", module, ["checked", *extra])
        print(f"Qwen Gather {module}: {result} (independent export)")
    result = verify("examples/census", "Intervention", ["corrected", "checked"])
    print(f"Census intervention: {result} (independent export)")
    for module in ("packed", "ordered", "decoder"):
        result = verify("examples/census", module, ["checked"])
        print(f"Census {module}: {result} (independent export)")
    for module in ("ordered", "decoder", "refused"):
        result = verify("examples/census/qwen", module, ["checked"])
        print(f"Qwen census {module}: {result} (independent export)")
    for module in ("Small", "Weights", "Activation", "Byte"):
        result = verify("examples/reciprocal", module, ["checked"])
        print(f"Reciprocal {module}: {result} (independent export)")


if __name__ == "__main__":
    main()
