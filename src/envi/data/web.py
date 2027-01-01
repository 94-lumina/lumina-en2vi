"""Turn FineTranslations files into aligned, filtered sentence pairs.

Usage: python -I -m envi.data.web FILE.parquet [...] [--limit DOCUMENTS]
The originals are Vietnamese and the English side is machine translated, so pairs are reversed.
Output: data/web/<name>.jsonl and <name>.stats.json. A file already done is skipped.
"""

import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

from envi.data import webtext
from envi.data.align import Embed, align
from envi.data.normalize import match_key, normalize

SOURCE = "finetranslations"
DOCS_PER_STEP = 500


def _chunks(row: dict) -> list[tuple[list[str], list[str]]] | None:
    """(English sentences, Vietnamese sentences) for each chunk, or None if unusable."""
    vi_chunks, en_chunks = row.get("og_chunks"), row.get("translated_chunks")
    if not vi_chunks or not en_chunks or len(vi_chunks) != len(en_chunks):
        return None
    return [
        ([normalize(s) for s in webtext.sentences(en)], [normalize(s) for s in webtext.sentences(vi)])
        for vi, en in zip(vi_chunks, en_chunks)
    ]


def _warm_texts(prepared: list) -> list[str]:
    """Everything the aligner will certainly ask for, so it can be embedded in large batches."""
    texts = []
    for chunks in prepared:
        for en, vi in chunks or []:
            texts += en + vi
            if len(en) != len(vi):
                texts += [f"{a} {b}" for side in (en, vi) for a, b in zip(side, side[1:])]
    return texts


def domain_and_fiction(row: dict) -> tuple[str, bool]:
    url = row.get("url") or ""
    return webtext.domain(url), webtext.looks_like_fiction(url, "\n".join(row.get("og_chunks") or []))


def process(
    rows: list[dict],
    embed: Embed,
    name: str,
    exclude: set[str],
    first: int = 0,
    seen: set[int] | None = None,
    stories: set[str] | None = None,
) -> tuple[list[dict], dict]:
    """Records for a batch of one file's documents, and counts of what was kept and left out.

    For a file read in batches, pass the number of the first document, one `seen` set for all
    batches, and the story domains found over the whole file.
    """
    flags = [domain_and_fiction(row) for row in rows]
    if stories is None:
        stories = webtext.story_domains(flags)
    seen = set() if seen is None else seen
    records, rejected, skipped = [], Counter(), 0
    for start in range(0, len(rows), DOCS_PER_STEP):
        prepared = [_chunks(row) for row in rows[start : start + DOCS_PER_STEP]]
        if hasattr(embed, "warm"):
            embed.warm(_warm_texts(prepared))
        for offset, chunks in enumerate(prepared):
            number = first + start + offset
            if chunks is None:
                skipped += 1
                continue
            domain, fiction = flags[start + offset]
            tier = "personal" if fiction or domain in stories else "public"
            position = 0
            for en, vi in chunks:
                for pair in align(en, vi, embed):
                    reason = webtext.reject_reason(pair.en, pair.vi)
                    both = _key(pair.en, pair.vi)
                    if not reason and match_key(pair.en) in exclude:
                        reason = "test-set"
                    if not reason and both in seen:
                        reason = "duplicate"
                    if reason:
                        rejected[reason] += 1
                        continue
                    seen.add(both)
                    records.append(
                        {"doc_id": f"{name}-{number}", "pos": position + pair.pos, "en": pair.en, "vi": pair.vi,
                         "style": webtext.style_of(pair.en, pair.vi), "source": SOURCE, "tier": tier,
                         "score": round(pair.score, 3)}
                    )
                position += len(en)
        if hasattr(embed, "clear"):
            embed.clear()

    stats = {
        "documents": len(rows),
        "skipped": skipped,
        "pairs": len(records),
        "rejected": dict(rejected),
        "tier": dict(Counter(r["tier"] for r in records)),
        "style": dict(Counter(r["style"] for r in records)),
    }
    return records, stats


def _key(en: str, vi: str) -> int:
    # A hash is enough to remember millions of pairs.
    return hash((match_key(en), match_key(vi)))


def resume(temporary: Path, batch: int) -> tuple[int, set[int], int, Counter, Counter]:
    """Trim an unfinished output to whole batches of documents.

    Returns the documents already done, the pairs seen, their number, and counts by tier and
    style. The last batch found may be incomplete, so it is dropped and done again.
    """
    seen: set[int] = set()
    tiers, styles = Counter(), Counter()
    if not temporary.exists():
        return 0, seen, 0, tiers, styles

    def records():
        with temporary.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    return
                yield int(record["doc_id"].rsplit("-", 1)[1]), line, record

    last = max((number for number, _, _ in records()), default=0)
    done = last // batch * batch
    trimmed = temporary.with_suffix(".trim")
    pairs = 0
    with trimmed.open("w", encoding="utf-8", newline="\n") as handle:
        for number, line, record in records():
            if number >= done:
                break
            handle.write(line)
            seen.add(_key(record["en"], record["vi"]))
            tiers[record["tier"]] += 1
            styles[record["style"]] += 1
            pairs += 1
    trimmed.replace(temporary)
    return done, seen, pairs, tiers, styles


def shared_story_domains(out_dir: Path, name: str, found: set[str]) -> set[str]:
    """Record one file's story domains, and return those of every file seen so far."""
    (out_dir / f"{name}.domains.txt").write_text(
        "".join(f"{domain}\n" for domain in sorted(found)), encoding="utf-8", newline="\n"
    )
    return {
        domain
        for path in out_dir.glob("*.domains.txt")
        for domain in path.read_text(encoding="utf-8").splitlines()
    }


def test_set_keys(folder: Path) -> set[str]:
    """English lines that must never appear in training data."""
    keys = set()
    for path in folder.glob("*.csv"):
        with path.open(encoding="utf-8-sig", newline="") as handle:
            keys |= {match_key(row["english"]) for row in csv.DictReader(handle)}
    return keys


def _batches(parquet, columns: list[str], limit: int | None):
    """Rows in manageable lists, so a whole file never sits in memory."""
    left = limit or parquet.metadata.num_rows
    for batch in parquet.iter_batches(batch_size=DOCS_PER_STEP * 4, columns=columns):
        rows = batch.to_pylist()[:left]
        if not rows:
            return
        left -= len(rows)
        yield rows


def main() -> None:
    parser = argparse.ArgumentParser(prog="envi.data.web", description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--limit", type=int, help="read only the first documents of each file")
    args = parser.parse_args()

    # Imported here so the rest of the module works without the data libraries.
    import pyarrow.parquet as pq

    from envi.data.embed import Labse

    embed = Labse(Path("data/models/labse"))
    exclude = test_set_keys(Path("testsets"))
    out_dir = Path("data/web")
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in args.files:
        # A trial on part of a file must not look like the finished file.
        name = f"{path.stem}.first{args.limit}" if args.limit else path.stem
        out = out_dir / f"{name}.jsonl"
        if out.exists():
            print(f"{out.name} exists, skipped")
            continue
        start = time.perf_counter()
        parquet = pq.ParquetFile(path)
        flags = [
            domain_and_fiction(row)
            for rows in _batches(parquet, ["og_chunks", "url"], args.limit)
            for row in rows
        ]
        stories = shared_story_domains(out_dir, name, webtext.story_domains(flags))

        temporary = out.with_suffix(".tmp")
        resumed, seen, pairs, tiers, styles = resume(temporary, DOCS_PER_STEP * 4)
        if resumed:
            print(f"{name}: resuming after {resumed} documents, {pairs} pairs", flush=True)
        # Rejections are counted for this run only.
        totals = {"skipped": 0, "pairs": pairs}
        rejected = Counter()
        done = 0
        with temporary.open("a", encoding="utf-8", newline="\n") as handle:
            for rows in _batches(parquet, ["og_chunks", "translated_chunks", "url"], args.limit):
                if done < resumed:
                    done += len(rows)
                    continue
                records, stats = process(rows, embed, path.stem, exclude, done, seen, stories)
                handle.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
                done += len(rows)
                totals["skipped"] += stats["skipped"]
                totals["pairs"] += stats["pairs"]
                rejected.update(stats["rejected"])
                tiers.update(stats["tier"])
                styles.update(stats["style"])
                elapsed = time.perf_counter() - start
                print(f"{name}: {done}/{len(flags)} documents, {totals['pairs']} pairs, {elapsed:.0f} s", flush=True)
        temporary.replace(out)

        summary = {
            "documents": done, **totals, "resumed_after": resumed, "rejected": dict(rejected),
            "tier": dict(tiers), "style": dict(styles),
            "story_domains": len(stories), "seconds": round(time.perf_counter() - start),
        }
        (out_dir / f"{name}.stats.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
