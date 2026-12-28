#!/usr/bin/env python3
"""Translate and check a static whole attention graph, preserving its container.

Use --out for a new result bundle, --check for validation only or
--emit-lean for the replayable certificate. Supplying --inputs also compiles
and executes both artifacts. Only compile modules from trusted sources.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import BadZipFile

from attention_cpu import compare, load_inputs
from attention_gate import digest, validate
from attention_ir import Container
from check_mlir import ir, require


def release(root, source, checked, inputs=None, backend="xla", record_differences=False):
    """Write only after certification and any requested runtime comparison."""
    require(checked.code == 0 and checked.output, "cannot release an unapproved rewrite")
    report = dict(checked.report)
    require(report["before_sha256"] == digest(source) and report["target_sha256"] == digest(checked.output),
            "artifact changed after verification")
    if inputs is not None:
        observed = compare(source, checked.output, inputs, backend, root)
        report["execution"] = observed
        if not observed["equal_bytes"] and not record_differences:
            return 4, {**report, "status": "runtime_difference"}
    if root:
        ext = Container.detect(checked.output).suffix
        (root / f"optimized.{ext}").write_bytes(checked.output)
        if checked.intermediate:
            (root / f"intermediate.{ext}").write_bytes(checked.intermediate)
        (root / "certificate.lean").write_text(checked.proof)
        (root / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return 0, report


def run(args):
    require(not args.record_differences or args.inputs, "--record-differences requires --inputs")
    require(not args.backend or args.inputs, "--backend requires --inputs")
    require(not (args.emit_lean and args.inputs), "use --check or --out for execution")
    require(not args.out or not args.out.exists(), "choose a new --out directory")
    source = args.source.read_bytes()
    candidate = args.candidate.read_bytes() if args.candidate else None
    checked = validate(source, args.mode, candidate=candidate,
                       allow_same_inputs=args.allow_same_inputs or args.emit_lean)
    if args.emit_lean:
        sys.stdout.write(checked.proof)
    if checked.code or args.emit_lean:
        return checked.code, checked.report
    arrays = load_inputs(source, args.inputs) if args.inputs is not None else None
    options = (source, checked, arrays, args.backend or "xla", args.record_differences)
    if args.check:
        return release(None, *options)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        root = Path(tmp) / "verified"
        root.mkdir()
        code, report = release(root, *options)
        if code == 0:
            root.rename(args.out)
        return code, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--mode", choices=("hoist", "grouped"), default="hoist",
                        help="transpose compact keys, optionally followed by grouped dots")
    parser.add_argument("--candidate", type=Path, help="validate this externally supplied final artifact")
    parser.add_argument("--allow-same-inputs", action="store_true",
                        help="accept operand equivalence with potentially different numerical behavior")
    dest = parser.add_mutually_exclusive_group(required=True)
    dest.add_argument("--out", type=Path, help="new directory for optimized artifact, certificate and audit report")
    dest.add_argument("--check", action="store_true", help="validate without publishing artifacts")
    dest.add_argument("--emit-lean", action="store_true", help="print just the checked Lean module")
    parser.add_argument("--inputs", type=Path, help="execute both programs on an NPZ with keys arg0, arg1, ...")
    parser.add_argument("--backend", choices=("xla", "iree", "both"), help="CPU compiler, defaults to XLA")
    parser.add_argument("--record-differences", action="store_true",
                        help="allow sample differences and record the observed output fingerprints")
    args = parser.parse_args()
    try:
        code, report = run(args)
        print(json.dumps(report, allow_nan=False), file=sys.stderr)
        return code
    except (ValueError, OSError, RuntimeError, TypeError, KeyError, ir.MLIRError,
            IndexError, OverflowError, EOFError, BadZipFile, subprocess.SubprocessError) as error:
        print(json.dumps({"status": "invalid", "error": str(error)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
