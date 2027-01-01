"""Scores for one test set."""

import csv
import math
from collections.abc import Sequence
from pathlib import Path

from sacrebleu.metrics import BLEU, CHRF

from envi.data.normalize import normalize
from envi.markup import parse_glossary, protected_tokens


def load_rows(path: Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def token_preservation(rows: Sequence[dict], outputs: Sequence[str]) -> float | None:
    """Share of lines with protected tokens whose tokens all survive, no more and no fewer."""
    checks = [
        protected_tokens(row["english"]) == protected_tokens(output)
        for row, output in zip(rows, outputs, strict=True)
        if protected_tokens(row["english"])
    ]
    return sum(checks) / len(checks) if checks else None


def term_accuracy(rows: Sequence[dict], outputs: Sequence[str]) -> float | None:
    """Share of requested glossary terms present in the output."""
    checks = [
        normalize(target).casefold() in normalize(output).casefold()
        for row, output in zip(rows, outputs, strict=True)
        if row.get("glossary")
        for _, target in parse_glossary(row["glossary"])
    ]
    return sum(checks) / len(checks) if checks else None


def _chrf(outputs: list[str], references: list[str]) -> float:
    return CHRF().corpus_score(outputs, [references]).score


def score_set(rows: Sequence[dict], outputs: Sequence[str]) -> dict:
    if len(rows) != len(outputs):
        raise ValueError(f"{len(outputs)} outputs for {len(rows)} rows")
    outputs = [normalize(output) for output in outputs]
    references = [normalize(row["vietnamese"]) for row in rows]
    by_style = {}
    for style in sorted({row["style"] for row in rows}):
        picked = [i for i, row in enumerate(rows) if row["style"] == style]
        by_style[style] = _chrf([outputs[i] for i in picked], [references[i] for i in picked])
    return {
        "lines": len(rows),
        "chrf": _chrf(outputs, references),
        "bleu": BLEU().corpus_score(outputs, [references]).score,
        "chrf_by_style": by_style,
        "tokens_preserved": token_preservation(rows, outputs),
        "term_accuracy": term_accuracy(rows, outputs),
    }


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q / 100 * len(ordered)) - 1)]
