"""The encoded training set on disk, made once and mapped into memory.

Usage: python -I -m envi.train.cache TIER SIZE     (public|personal, tiny|full)
Writes data/dataset/TIER/tokens-spm<size>/. A training run makes it too, if it is missing.
"""

import argparse
import hashlib
import json
from array import array
from itertools import islice
from pathlib import Path

import numpy as np
import sentencepiece as spm

from envi.train import data

CHUNK = 100_000  # records between progress messages
VOCAB = {"tiny": 16000, "full": 32000}


def _describe(train: Path, tokenizer: Path, tier: str) -> dict:
    """What a cache must have been made from to be used again."""
    status = train.stat()
    return {
        "tier": tier,
        "columns": data.COLUMNS,
        "train_bytes": status.st_size,
        "train_changed": status.st_mtime_ns,
        "tokenizer": hashlib.sha1(tokenizer.read_bytes()).hexdigest(),
    }


def _write(folder: Path, train: Path, sp: spm.SentencePieceProcessor, tier: str) -> int:
    count, offset = 0, 0
    with train.open(encoding="utf-8") as source, \
            (folder / "tokens.bin").open("wb") as tokens, (folder / "index.bin").open("wb") as index:
        while lines := list(islice(source, CHUNK)):
            ids, rows = array("H"), array("q")
            for line in lines:
                encoded, row = data.encode_record(json.loads(line), sp, tier)
                row[data.OFFSET] = offset + len(ids)
                ids.extend(encoded)
                rows.extend(row)
            ids.tofile(tokens)
            rows.tofile(index)
            offset += len(ids)
            count += len(lines)
            print(f"tokenized {count} pairs", flush=True)
    return count


def open_dataset(dataset: Path, tokenizer: Path, tier: str) -> data.Dataset:
    """The training set of a dataset folder, encoding it first if needed."""
    folder = dataset / f"tokens-{tokenizer.stem}"
    meta = folder / "meta.json"
    wanted = _describe(dataset / "train.jsonl", tokenizer, tier)
    found = json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else {}
    if {key: found.get(key) for key in wanted} != wanted:
        folder.mkdir(exist_ok=True)
        # Without this file the folder counts as unfinished.
        meta.unlink(missing_ok=True)
        sp = spm.SentencePieceProcessor(model_file=str(tokenizer))
        found = {**wanted, "pairs": _write(folder, dataset / "train.jsonl", sp, tier)}
        meta.write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8")
    tokens = np.memmap(folder / "tokens.bin", dtype=np.uint16, mode="r")
    index = np.memmap(folder / "index.bin", dtype=np.int64, mode="r").reshape(-1, data.COLUMNS)
    return data.Dataset(tokens, index)


def main() -> None:
    parser = argparse.ArgumentParser(prog="envi.train.cache", description=__doc__)
    parser.add_argument("tier", choices=["public", "personal"])
    parser.add_argument("size", choices=list(VOCAB))
    args = parser.parse_args()
    examples = open_dataset(
        Path("data/dataset") / args.tier, Path("data/tokenizer") / f"spm{VOCAB[args.size]}.model", args.tier
    )
    print(f"{len(examples)} pairs, {examples.tokens.size} tokens")


if __name__ == "__main__":
    main()
