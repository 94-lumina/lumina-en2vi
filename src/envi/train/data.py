"""Training examples, and how they are batched.

Examples live in two arrays: all token ids in a row, and one index row per example. Both can be
held in memory or mapped from disk (see cache.py), so tens of millions of pairs fit.
"""

import json
import random
from array import array
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch

from envi import inputs
from envi.data.tokenizer import STYLES

CONTEXT_DROP = 0.5
# Examples are sorted by length within pools this large, so batches carry little padding.
POOL = 20_000
# Columns of an index row. The parts follow each other from OFFSET: hints, previous lines, current, target.
OFFSET, PREVIOUS_FIRST, PREVIOUS_SECOND, CURRENT, TARGET, STYLE, CONTEXT, HINTS = range(8)
COLUMNS = 8


@dataclass(frozen=True, slots=True)
class Example:
    style: str
    previous: tuple[Sequence[int], ...]
    current: Sequence[int]
    target: Sequence[int]
    hints: Sequence[int] = ()


class Dataset:
    def __init__(self, tokens: np.ndarray, index: np.ndarray):
        self.tokens, self.index = tokens, index

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, key):
        if isinstance(key, slice):
            return Dataset(self.tokens, self.index[key])
        offset, first, second, current, target, style, context, hinted = map(int, self.index[key])
        hints = self.tokens[offset : offset + hinted]
        offset += hinted
        lengths = (first, second)[:context]
        parts = []
        for length in (*lengths, current, target):
            parts.append(self.tokens[offset : offset + length])
            offset += length
        return Example(STYLES[style], tuple(parts[:context]), parts[-2], parts[-1], hints)


def encode_record(record: dict, sp: spm.SentencePieceProcessor, tier: str) -> tuple[list[int], list[int]]:
    """One dataset record as its token ids and its index row, without the offset."""
    if tier == "public" and record["tier"] != "public":
        raise ValueError("a public run cannot use personal-tier data")
    previous = [inputs.encode_text(sp, text) for text in record["prev"][-inputs.CONTEXT_LINES :]]
    current = inputs.encode_text(sp, record["en"])
    target = inputs.encode_target(sp, record["vi"])
    hints = inputs.encode_hints(sp, record.get("terms", ()))
    lengths = [len(line) for line in previous] + [0] * (inputs.CONTEXT_LINES - len(previous))
    row = [0, *lengths, len(current), len(target), STYLES.index(record["style"]), len(previous), len(hints)]
    return [i for line in (hints, *previous, current, target) for i in line], row


def _sample(path: Path, pairs: int | None, sources: dict[str, int] | None) -> Iterator[dict]:
    """All records, or about `pairs` of them: small sources whole, a share of the large ones."""
    share, whole = 1.0, set()
    if pairs is not None:
        whole = {source for source, count in sources.items() if count <= pairs // 5}
        large = sum(count for source, count in sources.items() if source not in whole)
        share = max(pairs - sum(sources[source] for source in whole), 0) / large if large else 0
    rng = random.Random(0)
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if pairs is None or record["source"] in whole or rng.random() < share:
                yield record


def load(
    path: Path, sp: spm.SentencePieceProcessor, tier: str, pairs: int | None = None, sources: dict[str, int] | None = None
) -> Dataset:
    """Encode a dataset file into memory."""
    tokens, rows = array("H"), []
    for record in _sample(path, pairs, sources):
        ids, row = encode_record(record, sp, tier)
        row[OFFSET] = len(tokens)
        tokens.extend(ids)
        rows.append(row)
    return Dataset(np.frombuffer(tokens, dtype=np.uint16), np.array(rows, dtype=np.int64).reshape(-1, COLUMNS))


class Plan(Sequence):
    """The batches of an epoch, each a list of (example number, keep its context)."""

    def __init__(self, order: np.ndarray, keep: np.ndarray, batches: np.ndarray):
        self._order, self._keep, self._batches = order, keep, batches

    def __len__(self) -> int:
        return len(self._batches)

    def __getitem__(self, position: int) -> list[tuple[int, bool]]:
        start, end = self._batches[position]
        numbers = self._order[start:end]
        return list(zip(numbers.tolist(), self._keep[numbers].tolist()))


def plan(
    examples: Dataset,
    sp: spm.SentencePieceProcessor,
    epoch: int,
    seed: int,
    max_tokens: int,
    drop: float = CONTEXT_DROP,
) -> Plan:
    """Split one epoch into batches within the token budget. Same arguments, same plan."""
    rng = np.random.default_rng([seed, epoch])
    index = np.asarray(examples.index)
    context = index[:, CONTEXT]
    keep = (context > 0) & (rng.random(len(index)) >= drop)
    previous = index[:, PREVIOUS_FIRST] + index[:, PREVIOUS_SECOND] + context
    source = np.minimum(index[:, CURRENT] + 2 + index[:, HINTS] + keep * previous, inputs.MAX_TOKENS)
    target = index[:, TARGET]

    order = rng.permutation(len(index))
    batches = []
    for start in range(0, len(order), POOL):
        pool = order[start : start + POOL]
        pool = pool[np.lexsort((target[pool], source[pool]))]
        order[start : start + POOL] = pool
        begin, longest_source, longest_target = start, 0, 0
        for at, (length, goal) in enumerate(zip(source[pool].tolist(), target[pool].tolist()), start):
            longest_source, longest_target = max(longest_source, length), max(longest_target, goal)
            if at > begin and (at - begin + 1) * (longest_source + longest_target) > max_tokens:
                batches.append((begin, at))
                begin, longest_source, longest_target = at, length, goal
        batches.append((begin, start + len(pool)))
    return Plan(order, keep, np.array(batches, dtype=np.int64).reshape(-1, 2)[rng.permutation(len(batches))])


def pad_rows(rows: list, pad: int) -> torch.Tensor:
    width = max(map(len, rows))
    return torch.tensor([list(row) + [pad] * (width - len(row)) for row in rows], dtype=torch.long)


def collate(
    examples: Dataset, sp: spm.SentencePieceProcessor, batch: list[tuple[int, bool]], pad: int,
    neutral: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Source ids, their attention mask, and target ids, all padded."""
    sources, targets = [], []
    for number, keep in batch:
        example = examples[number]
        previous = [line.tolist() for line in example.previous] if keep else []
        style = "neutral" if neutral else example.style
        current, hints = example.current.tolist(), [int(i) for i in example.hints]
        sources.append(inputs.assemble(sp, style, previous, current, hints=hints))
        targets.append(example.target.tolist())
    source = pad_rows(sources, pad)
    return source, (source != pad).long(), pad_rows(targets, pad)
