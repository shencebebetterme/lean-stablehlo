"""Bounded, digest-checked downloads and static inputs for the MiniLM experiment."""

import csv
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen

import numpy as np
from tokenizers import Tokenizer

from check_mlir import ROOT, require
from minilm_graph import exact


REPO = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
WEIGHTS = "onnx/model_qint8_avx512_vnni.onnx"
TOKENIZER = "tokenizer.json"
FILES = {
    WEIGHTS: (23026053, "4278337fd0ff3c68bfb6291042cad8ab363e1d9fbc43dcb499fe91c871902474"),
    TOKENIZER: (466247, "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"),
}
BANK_REPO = "PolyAI-LDN/task-specific-datasets"
BANK_REVISION = "57ec275d8078af65b7731c2a98be812d844a6d6b"
TRAIN, TEST = "banking_data/train.csv", "banking_data/test.csv"
BANK_FILES = {
    TRAIN: (839073, "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b"),
    TEST: (239961, "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d"),
}
NAMES = ("input_ids", "attention_mask", "token_type_ids")
SEARCH = ROOT / "examples/minilm/search.json"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fetch(cache: Path, name: str, download: bool) -> bytes:
    """Read the exact immutable artifact. Existing bytes are never replaced."""
    if name in BANK_FILES:
        size, digest = BANK_FILES[name]
        url = f"https://raw.githubusercontent.com/{BANK_REPO}/{BANK_REVISION}/{name}"
    else:
        size, digest = FILES[name]
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
    dest = cache / name
    if dest.exists():
        with dest.open("rb") as stream:
            data = stream.read(size + 1)
        require(len(data) == size and sha(data) == digest, f"unexpected cached bytes for {name}")
        return data
    require(download, f"missing {dest}, use --download to fetch pinned model files")
    for suffix in ("", "?download=true"):
        try:
            with urlopen(url + suffix, timeout=90) as response:
                data = response.read(size + 1)
            break
        except OSError:
            if suffix:
                raise
    require(len(data) == size and sha(data) == digest, f"unexpected downloaded bytes for {name}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent) as tmp:
        tmp.write(data)
        tmp.flush()
        try:
            os.link(tmp.name, dest)
        except FileExistsError:
            return fetch(cache, name, False)
    return data


def encode(cache, download, texts):
    tokenizer = Tokenizer.from_buffer(fetch(cache, TOKENIZER, download))
    tokenizer.enable_truncation(max_length=64)
    tokenizer.enable_padding(length=64)
    encoded = tokenizer.encode_batch(texts)
    values = ([v.ids for v in encoded], [v.attention_mask for v in encoded],
              [v.type_ids for v in encoded])
    return {k: np.asarray(v, np.int64) for k, v in zip(NAMES, values, strict=True)}


def search(cache, download):
    fixture = json.loads(SEARCH.read_text())
    texts = fixture["queries"] + fixture["documents"]
    return encode(cache, download, texts), len(fixture["queries"])


def banking(cache, download, split):
    raw = fetch(cache, split, download)
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
    require(len(rows) == (10003 if split == TRAIN else 3080), "unexpected BANKING77 row count")
    labels = [row["category"] for row in rows]
    require(len(set(labels)) == 77, "expected all 77 intent categories")
    return encode(cache, download, [row["text"] for row in rows]), labels


def load(path):
    with np.load(path, allow_pickle=False) as feeds:
        require(set(feeds.files) == set(NAMES), f"expected exactly {NAMES} in the input archive")
        return {name: feeds[name] for name in NAMES}


def validate(feed):
    ids, masks, types = (feed[name] for name in NAMES)
    require(ids.ndim == 2 and min(ids.shape) > 0 and ids.shape[1] <= 256,
            "expected positive [batch,sequence] with sequence at most 256")
    require(all(a.shape == ids.shape and a.dtype == np.int64 for a in (ids, masks, types)),
            "expected matching int64 token, mask and type arrays")
    require(ids.min() >= 0 and ids.max() < 30522, "token outside the MiniLM vocabulary")
    require(masks.min() >= 0 and masks.max() <= 1 and masks.any(axis=1).all(),
            "expected a nonempty binary mask per row")
    require(types.min() >= 0 and types.max() <= 1, "invalid token type")


def batches(feed, batch):
    """Repeat the final row if necessary, before per-batch dynamic quantization."""
    count = len(feed["input_ids"])
    for start in range(0, count, batch):
        indices = np.minimum(np.arange(start, start + batch), count - 1)
        yield {k: v[indices] for k, v in feed.items()}


def check_sample(path, actual):
    with np.load(path, allow_pickle=False) as sample:
        require(set(sample.files) == set(actual), "expected a first-query projection sample")
        for name, array in actual.items():
            exact(f"external sample {name}", array, sample[name])
