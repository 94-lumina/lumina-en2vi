"""Generate dialogue scenes in bulk: parallel, and safe to stop and run again.

Usage: python -m envi.data.generate MODEL [--workers N]
Output goes to data/synthetic/MODEL/: scenes.jsonl (appended to on every run) and sample.csv.
"""

import argparse
import csv
import http.client
import json
import random
import threading
import time
import urllib.error
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from envi.data import deepseek, synth

# Scenes per group, about 11 lines each. Weighted towards what web data covers poorly.
COUNTS = {"epic": 1500, "couple": 1100, "rough": 800, "casual": 500, "formal": 400, "neutral": 300}
ATTEMPTS = 4
# Retrying cannot help: bad key, or no money left.
FATAL_CODES = {401, 402}
SAMPLE_COLUMNS = ["scene", "speaker", "style", "en", "vi", "flags", "rating"]


def _load(path: Path) -> list[dict]:
    """Records of complete scenes; a line cut off by a crash drops its whole scene."""
    if not path.exists():
        return []
    records, broken = [], False
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            broken = True
    if broken and records and records[-1]["pos"] > 1:
        last = records[-1]["doc_id"]
        records = [r for r in records if r["doc_id"] != last]
    return records


def _lines(records: list[dict]) -> str:
    return "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)


def _scene(
    spec: synth.Spec, chat: synth.Chat, source: str, pause: Callable[[float], None], stop: threading.Event
) -> list[dict] | None:
    for attempt in range(ATTEMPTS):
        if stop.is_set():
            return None
        try:
            records = synth.generate_scene(spec, chat, source)
        except urllib.error.HTTPError as error:
            if error.code in FATAL_CODES:
                # Set here, not in the main thread, so other workers stop before their next paid call.
                stop.set()
                raise
            records = None
        except (OSError, http.client.HTTPException, ValueError, KeyError):
            records = None
        if records:
            return records
        if attempt < ATTEMPTS - 1:
            pause(2**attempt)
    return None


def run(
    chat: synth.Chat,
    counts: dict[str, int],
    out_dir: Path,
    source: str,
    workers: int = 1,
    pause: Callable[[float], None] = time.sleep,
) -> dict:
    """Generate every scene in counts that out_dir does not hold yet."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "scenes.jsonl"
    existing = _load(path)
    path.write_text(_lines(existing), encoding="utf-8", newline="\n")
    done = {record["doc_id"] for record in existing}

    # Groups are interleaved, so stopping early still leaves every style in proportion.
    order = sorted((i / count, group, i) for group, count in counts.items() for i in range(1, count + 1))
    specs = [synth.sample_spec(group, i, f"{group}-{i:05d}") for _, group, i in order]
    todo = [spec for spec in specs if spec.doc_id not in done]

    written, failed = [], []
    pool = ThreadPoolExecutor(max_workers=workers)
    stop = threading.Event()
    try:
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            futures = {pool.submit(_scene, spec, chat, source, pause, stop): spec for spec in todo}
            fatal = None
            for number, future in enumerate(as_completed(futures), start=1):
                try:
                    records = future.result()
                except urllib.error.HTTPError as error:
                    # Keep collecting: scenes already paid for must still reach the file.
                    fatal = error
                    continue
                if records:
                    handle.write(_lines(records))
                    handle.flush()
                    written.append(records)
                else:
                    failed.append(futures[future].doc_id)
                if number % 200 == 0 and not stop.is_set():
                    print(f"{number}/{len(todo)} scenes", flush=True)
            if fatal:
                raise fatal
    finally:
        pool.shutdown(cancel_futures=True)

    records = existing + [record for scene in written for record in scene]
    return {
        "done_before": len(done),
        "written": len(written),
        "lines": len(records),
        "failed": failed,
        "flags": dict(Counter(flag for record in records for flag in record["flags"])),
        "duplicate_en": len(records) - len({record["en"] for record in records}),
        "then_endings": sum(scene[-1]["en"].startswith("Then") for scene in written),
    }


def write_sample(records: list[dict], path: Path, lines: int = 100) -> None:
    """Whole random scenes, about the same number of lines per style, for rating."""
    scenes: dict[str, list[dict]] = {}
    for record in records:
        scenes.setdefault(record["doc_id"], []).append(record)
    by_group: dict[str, list[str]] = {}
    for doc_id, scene in scenes.items():
        by_group.setdefault(scene[0]["style"], []).append(doc_id)

    rng = random.Random(0)
    rows: list[dict] = []
    share = lines / max(len(by_group), 1)
    for number, style in enumerate(sorted(by_group), start=1):
        ids = sorted(by_group[style])
        rng.shuffle(ids)
        for doc_id in ids:
            if len(rows) >= round(share * number):
                break
            rows += [
                {"scene": doc_id, "speaker": r["speaker"], "style": r["style"], "en": r["en"], "vi": r["vi"],
                 "flags": " ".join(r["flags"]), "rating": ""}
                for r in scenes[doc_id]
            ]

    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SAMPLE_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(prog="envi.data.generate", description=__doc__)
    parser.add_argument("model", help="a DeepSeek model name, or a folder under data/models/")
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()

    out_dir = Path("data/synthetic") / args.model
    if args.model in deepseek.PRICES:
        chat = deepseek.Client(deepseek.load_key(Path("AGENTS.local.md")), args.model)
        workers = args.workers
        print("balance before", chat.balance(), flush=True)
    else:
        # Imported here so the rest of the module works without the GPU libraries.
        from envi.eval import teacher

        chat = teacher.load_chat(Path("data/models") / args.model)
        workers = 1  # one GPU

    start = time.perf_counter()
    try:
        summary = run(chat, COUNTS, out_dir, source=args.model, workers=workers)
        print(json.dumps({**summary, "failed": len(summary["failed"])}, ensure_ascii=False, indent=1))
    finally:
        # Also report when the run stops early: what was spent and what is on disk.
        write_sample(_load(out_dir / "scenes.jsonl"), out_dir / "sample.csv")
        if isinstance(chat, deepseek.Client):
            print("usage", chat.usage)
            print("cost USD off-peak", round(deepseek.cost(chat.usage, chat.model, False), 4))
            print("balance after", chat.balance())
        print(f"time: {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
