"""Merge the corpora into training and validation files.

Usage: python -I -m envi.data.build TIER        (public or personal)
Reads data/synthetic/deepseek-flash/scenes.jsonl and data/web/*.jsonl, and writes
train.jsonl, valid.jsonl and stats.json to data/dataset/TIER/.

Each corpus file is first cleaned on its own, several at once, into data/dataset/TIER/parts/. An
interrupted build keeps the finished parts and does not read their files again.
"""

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from envi.data.normalize import match_key, normalize
from envi.data.web import test_set_keys

CONTEXT_LINES = 2
# Sentence positions this far apart still count as neighbouring lines.
CONTEXT_REACH = 2
VALID_PAIRS = 5000  # held out from each corpus
FIELDS = ("doc_id", "pos", "en", "vi", "style", "source", "tier")


def _records(paths: list[Path], tier: str, exclude: set[str]) -> Iterator[tuple[dict, str | None]]:
    """Every record of a corpus with its context, and why it cannot be used, if it cannot.

    Records of one document must be next to each other in the files.
    """
    for path in paths:
        document, previous = None, []
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                raw = json.loads(line)
                record = {key: raw[key] for key in FIELDS}
                record["en"], record["vi"] = normalize(raw["en"]), normalize(raw["vi"])
                if record["doc_id"] != document:
                    document, previous = record["doc_id"], []
                record["prev"] = [en for pos, en in previous if record["pos"] - pos <= CONTEXT_REACH]

                reason = None
                if tier == "public" and record["tier"] != "public":
                    reason = "personal-tier"
                elif match_key(record["en"]) in exclude:
                    reason = "test-set"
                elif raw.get("flags"):
                    reason = "flagged"
                # A test line must not reach training through the context either.
                if reason != "test-set":
                    nearby = previous + [(record["pos"], record["en"])]
                    previous = nearby[-CONTEXT_LINES:]
                else:
                    previous = []
                yield record, reason


def _pair_key(record: dict) -> str:
    """The same for the same words in every process, unlike hash()."""
    words = f"{match_key(record['en'])}\t{match_key(record['vi'])}"
    return hashlib.blake2b(words.encode(), digest_size=8).hexdigest()


def _prepare(path: Path, part: Path, tier: str, exclude: set[str], source: dict) -> str:
    """Clean one corpus file into a part.

    One line per record: document, why it is dropped, pair key, style, source and the record itself,
    separated by tabs. The file beside it says what it was made from and marks it as finished.
    """
    with part.open("w", encoding="utf-8", newline="\n") as handle:
        for record, reason in _records([path], tier, exclude):
            fields = [json.dumps(record["doc_id"]), reason or "", "", "", "", ""]
            if not reason:
                fields[2:] = [
                    _pair_key(record), record["style"], record["source"], json.dumps(record, ensure_ascii=False),
                ]
            handle.write("\t".join(fields) + "\n")
    part.with_suffix(".json").write_text(json.dumps(source), encoding="utf-8")
    return path.name


def _prepare_all(
    corpora: list[list[Path]], folder: Path, tier: str, exclude: set[str], workers: int
) -> list[list[Path]]:
    """The parts of every corpus file, making those that are missing or out of date."""
    folder.mkdir(parents=True, exist_ok=True)
    excluded = hashlib.sha1("\n".join(sorted(exclude)).encode()).hexdigest()
    parts, missing = [], []
    for number, paths in enumerate(corpora):
        parts.append([])
        for index, path in enumerate(paths):
            part = folder / f"{number}-{index}-{path.stem}.tsv"
            status = path.stat()
            source = {
                "file": path.name, "bytes": status.st_size, "changed": status.st_mtime_ns,
                "tier": tier, "excluded": excluded,
            }
            made = part.with_suffix(".json")
            if not made.exists() or json.loads(made.read_text(encoding="utf-8")) != source:
                made.unlink(missing_ok=True)
                missing.append((path, part, tier, exclude, source))
            parts[-1].append(part)

    def report(name: str, done: int) -> None:
        print(f"prepared {name} ({done}/{len(missing)})", flush=True)

    if workers > 1 and len(missing) > 1:
        with ProcessPoolExecutor(min(workers, len(missing))) as pool:
            futures = [pool.submit(_prepare, *arguments) for arguments in missing]
            for done, future in enumerate(as_completed(futures), 1):
                report(future.result(), done)
    else:
        for done, arguments in enumerate(missing, 1):
            report(_prepare(*arguments), done)
    return parts


def _lines(paths: list[Path]) -> Iterator[list[str]]:
    for path in paths:
        with path.open(encoding="utf-8", newline="\n") as handle:
            for line in handle:
                fields = line[:-1].split("\t", 5)
                fields[0] = json.loads(fields[0])
                yield fields


def _validation_documents(paths: list[Path], wanted: int) -> set[str]:
    """Whole documents to hold out, chosen by a hash so that runs agree."""
    counts = Counter(document for document, reason, *_ in _lines(paths) if not reason)
    chosen, pairs = set(), 0
    for doc_id in sorted(counts, key=lambda d: hashlib.sha1(d.encode()).digest()):
        if pairs >= wanted:
            break
        chosen.add(doc_id)
        pairs += counts[doc_id]
    return chosen


def _merge(parts: list[list[Path]], out_dir: Path, tier: str, valid_pairs: int) -> dict:
    """Write the training and validation files from the parts."""
    held = [_validation_documents(paths, valid_pairs) for paths in parts]
    print("chose the validation documents", flush=True)

    valid, valid_keys = [], set()
    for paths, documents in zip(parts, held):
        for document, reason, key, _, _, record in _lines(paths):
            if not reason and document in documents:
                valid.append(record)
                valid_keys.add(int(key, 16))
    print(f"collected {len(valid)} validation pairs", flush=True)

    dropped, sources, styles = Counter(), Counter(), Counter()
    seen: set[int] = set()
    temporary = out_dir / "train.tmp"
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for paths, documents in zip(parts, held):
            for document, reason, key, style, source, record in _lines(paths):
                if document in documents:
                    continue
                if not reason:
                    pair = int(key, 16)
                    # The same pair under another style is a different training example.
                    styled = hash((style, pair))
                    if pair in valid_keys:
                        reason = "in-validation"
                    elif styled in seen:
                        reason = "duplicate"
                if reason:
                    dropped[reason] += 1
                    continue
                seen.add(styled)
                sources[source] += 1
                styles[style] += 1
                handle.write(record + "\n")
    temporary.replace(out_dir / "train.jsonl")
    (out_dir / "valid.jsonl").write_text("".join(r + "\n" for r in valid), encoding="utf-8", newline="\n")

    stats = {
        "tier": tier,
        "train": sum(sources.values()),
        "valid": len(valid),
        "train_source": dict(sources),
        "train_style": dict(styles),
        "valid_source": dict(Counter(json.loads(r)["source"] for r in valid)),
        "dropped": dict(dropped),
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=1) + "\n", encoding="utf-8")
    return stats


def build(
    corpora: list[list[Path]], out_dir: Path, tier: str, exclude: set[str], valid_pairs: int = VALID_PAIRS,
    workers: int = 1,
) -> dict:
    """Write the dataset for one build.

    Each corpus is a list of files. Where two records repeat each other, the one from the
    earlier corpus is kept.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = _prepare_all(corpora, out_dir / "parts", tier, exclude, workers)
    stats = _merge(parts, out_dir, tier, valid_pairs)
    shutil.rmtree(out_dir / "parts")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(prog="envi.data.build", description=__doc__)
    parser.add_argument("tier", choices=["public", "personal"])
    args = parser.parse_args()

    synthetic = [Path("data/synthetic/deepseek-flash/scenes.jsonl")]
    # Files named like <name>.first100.jsonl are trials.
    web = sorted(p for p in Path("data/web").glob("*.jsonl") if ".first" not in p.name)
    if not web:
        raise SystemExit("no web corpus files in data/web")
    stats = build(
        [synthetic, web], Path("data/dataset") / args.tier, args.tier, test_set_keys(Path("testsets")),
        workers=os.cpu_count() or 1,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
