#!/usr/bin/env python3
"""Replay Qwen BF16-to-i8 compiler decisions and isolated activation and weight changes."""

import argparse
import json
from pathlib import Path
import sys
import tempfile

from attention_cpu import versions
from check_mlir import require
from qwen_activation import activation
from qwen_deploy import certify, deploy
import qwen_inputs as q
import qwen_ordered
import qwen_weights
from replay_qwen import environment


def experiment(args, root):
    path, tokenizer = q.load(args.cache, args.download)
    report = {"environment": {**environment(), **versions(args.backend)},
              "ordered_sha256": qwen_ordered.ORDERED_SHA256}
    if args.mode != "activation":
        source = qwen_weights.fetch(args)
        summary, changes = qwen_weights.trial(source, path, args.backend, root, args.reference)
        first = certify(changes, root)
        report["quantization"] = summary
        for key, result in summary["outputs"].items():
            print(key, result["profile"], result["different"], flush=True)
    if args.mode != "quantize":
        model = qwen_ordered.load(path, args.ordered)
        if args.mode != "activation":
            report["deployment"] = deploy(model, tokenizer, root, summary, changes, args.max_new_tokens, first)
        if args.mode in ("all", "activation"):
            result = activation(model, tokenizer, args.backend, root / "activation")
            report["activation"] = result
            print("activation", result["code"], "first tokens",
                  {k: v["token"] for k, v in result["prefill"].items()}, flush=True)
    (root / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("all", "activation", "weights", "quantize"), default="all",
                        help="quantize skips deployment, weights skips the live activation experiment")
    parser.add_argument("--source", type=Path, help="digest-pinned BF16 model.safetensors")
    parser.add_argument("--cache", default=Path("qwen-cache"), type=Path)
    parser.add_argument("--download", action="store_true", help="fetch missing pinned files")
    parser.add_argument("--ordered", type=Path, help="pinned perm.onnx instead of rebuilding it")
    parser.add_argument("--reference", type=Path, help="compare three external coordinate JSON files")
    parser.add_argument("--backend", choices=("xla", "iree", "both"), default="xla")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True, help="new artifact directory")
    args = parser.parse_args()
    try:
        require(1 <= args.max_new_tokens <= 32, "expected 1 to 32 tokens")
        require(args.mode != "activation" or not (args.source or args.reference),
                "activation mode does not read BF16 inputs")
        require(not args.out.exists(), "choose a new --out directory")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
            root = Path(tmp) / "diagnostic"
            root.mkdir()
            experiment(args, root)
            root.rename(args.out)
    except (ValueError, OSError) as error:
        print(str(error), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
