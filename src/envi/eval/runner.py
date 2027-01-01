"""Run a translator over every test set, one line at a time, and score it."""

import csv
import json
import time
from collections.abc import Callable
from pathlib import Path

from envi.eval import metrics


def evaluate(translate_set: Callable[[list[dict]], list[str]], testsets_dir: Path, out_dir: Path) -> dict:
    """Score a translator that handles all rows of a test set at once."""
    paths = sorted(Path(testsets_dir).glob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"no test sets in {testsets_dir}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sets = {}
    for path in paths:
        rows = metrics.load_rows(path)
        outputs = translate_set(rows)
        sets[path.stem] = metrics.score_set(rows, outputs)
        with (out_dir / path.name).open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["id", "english", "reference", "output"])
            writer.writerows(
                [row["id"], row["english"], row["vietnamese"], output]
                for row, output in zip(rows, outputs)
            )

    summary = {"sets": sets}
    _save(summary, out_dir)
    return summary


def _save(summary: dict, out_dir: Path) -> None:
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def run(translate: Callable[[str], str], testsets_dir: Path, out_dir: Path) -> dict:
    """Score a line-by-line translator and measure its latency."""
    latencies = []

    def translate_set(rows: list[dict]) -> list[str]:
        outputs = []
        for row in rows:
            start = time.perf_counter()
            outputs.append(translate(row["english"]))
            latencies.append((time.perf_counter() - start) * 1000)
        return outputs

    summary = evaluate(translate_set, testsets_dir, out_dir)
    summary["latency_ms"] = {"p50": metrics.percentile(latencies, 50), "p95": metrics.percentile(latencies, 95)}
    _save(summary, Path(out_dir))
    return summary
