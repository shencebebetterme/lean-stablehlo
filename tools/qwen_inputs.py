"""Load a pinned Qwen2.5 ONNX export and construct deterministic ChatML inputs."""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen

import numpy as np
from tokenizers import Tokenizer

from check_mlir import require


REPO = "onnx-community/Qwen2.5-0.5B-Instruct"
REVISION = "22942cb7d7ba4cc81bb4673549ca4d4614469b5e"
WEIGHTS = "onnx/model_int8.onnx"
FILES = {
    WEIGHTS: (512096557, "41834041ab1b29eff9fc592f1a29a1844133aea35832ea9fa91682be13016100"),
    "tokenizer.json": (7031673, "a8506e7111b80c6d8635951a02eab0f4e1a8e4e5772da83846579e97b16f61bf"),
    "config.json": (678, "777e01f0fbb3346eb229cb6fb278ed6533c1e4dcb9ebf4bed0f6e94ef17fa1b5"),
    "generation_config.json": (242, "f7e7ce458658b2d40d9eb213b91b77a8bf698845ab89360976722d7ac46928a3"),
}
CAPITAL = "What is the capital of France?"
SENSITIVE = "How do you pronounce this word?"
EOS = (151645, 151643)


@dataclass(frozen=True)
class Geometry:
    layers: int = 24
    kv: int = 2
    groups: int = 7
    width: int = 64
    vocab: int = 151936

    @property
    def heads(self):
        return self.kv * self.groups

    def ports(self, prefix):
        return [f"{prefix}.{i}.{kind}" for i in range(self.layers) for kind in ("key", "value")]

    def empty(self):
        return {key: np.empty((1, self.kv, 0, self.width), np.float32)
                for key in self.ports("past_key_values")}


QWEN = Geometry()


def check_file(path, name, files=None):
    length, digest = (FILES if files is None else files)[name]
    require(path.is_file() and path.stat().st_size == length, f"unexpected size for {name}")
    with path.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == digest, f"digest mismatch for {name}")


def fetch(cache: Path, name: str, download: bool, *, repo=REPO, revision=REVISION, files=None):
    """Bound downloads and check the entire file before publishing it in the cache."""
    files = FILES if files is None else files
    limit, _ = files[name]
    dest = cache / name
    if not dest.exists():
        require(download, f"missing {dest}, pass --download to fetch the pinned files")
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
        for suffix in ("", "?download=true"):
            try:
                with tempfile.NamedTemporaryFile(dir=dest.parent) as tmp:
                    with urlopen(url + suffix, timeout=120) as response:
                        while chunk := response.read(1 << 20):
                            require(tmp.tell() + len(chunk) <= limit, f"excess download for {name}")
                            tmp.write(chunk)
                    tmp.flush()
                    check_file(Path(tmp.name), name, files)
                    try:
                        os.link(tmp.name, dest)
                    except FileExistsError:
                        pass
                break
            except OSError:
                if suffix:
                    raise
    check_file(dest, name, files)
    return dest


def load(cache, download):
    files = {name: fetch(cache, name, download) for name in FILES}
    config = json.loads(files["config.json"].read_text())
    generation = json.loads(files["generation_config.json"].read_text())
    require(config["model_type"] == "qwen2" and config["num_hidden_layers"] == QWEN.layers and
            config["num_key_value_heads"] == QWEN.kv and config["num_attention_heads"] == QWEN.heads and
            config["hidden_size"] == QWEN.width * QWEN.heads and config["vocab_size"] == QWEN.vocab and
            config["max_position_embeddings"] == 32768 and not config["use_sliding_window"] and
            tuple(generation["eos_token_id"]) == EOS, "unexpected Qwen2 attention geometry or stop ids")
    return files[WEIGHTS], Tokenizer.from_file(str(files["tokenizer.json"]))


def encode(tokenizer, question):
    text = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n")
    return tokenizer.encode(text, add_special_tokens=False).ids


def inputs(geometry, ids, past, cursor):
    require(len(ids) > 0 and min(ids) >= 0 and max(ids) < geometry.vocab, "invalid token ids")
    require(set(past) == set(geometry.ports("past_key_values")), "missing cache entries")
    require(all(x.shape == (1, geometry.kv, cursor, geometry.width) and x.dtype == np.float32
                for x in past.values()), "past cache has the wrong live length, shape or dtype")
    end = cursor + len(ids)
    return {**past, "input_ids": np.array([ids], np.int64), "attention_mask": np.ones((1, end), np.int64),
            "position_ids": np.arange(cursor, end, dtype=np.int64)[None, :]}
