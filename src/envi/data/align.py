"""Pair English and Vietnamese sentences by embedding similarity.

Dynamic programming over one-to-one, one-to-two and two-to-one matches, keeping order.
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch

# embed(texts) -> unit vectors, one row per text
Embed = Callable[[list[str]], torch.Tensor]

MIN_SCORE = 0.7
# (English sentences, Vietnamese sentences) taken by one match
MOVES = ((1, 1), (1, 2), (2, 1))


@dataclass(frozen=True)
class Pair:
    pos: int  # index of the first English sentence
    en: str
    vi: str
    score: float


def align(en: list[str], vi: list[str], embed: Embed, min_score: float = MIN_SCORE) -> list[Pair]:
    if not en or not vi:
        return []
    if len(en) == len(vi):
        # The common case needs no merged candidates, which saves most of the embedding work.
        scores = (embed(en) * embed(vi)).sum(dim=1).tolist()
        if min(scores) >= min_score:
            return [Pair(i, e, v, s) for i, (e, v, s) in enumerate(zip(en, vi, scores))]

    def spans(side: list[str]) -> dict[tuple[int, int], int]:
        return {(i, n): 0 for n in (1, 2) for i in range(len(side) - n + 1)}

    en_spans, vi_spans = spans(en), spans(vi)
    vectors = []
    for side, table in ((en, en_spans), (vi, vi_spans)):
        for row, (i, n) in enumerate(table):
            table[i, n] = row
        vectors.append(embed([" ".join(side[i : i + n]) for i, n in table]))
    similarity = (vectors[0] @ vectors[1].T).tolist()

    # best[i][j]: highest total gain using the first i English and j Vietnamese sentences.
    best = [[0.0] * (len(vi) + 1) for _ in range(len(en) + 1)]
    back: list[list[tuple | None]] = [[None] * (len(vi) + 1) for _ in range(len(en) + 1)]
    for i in range(len(en) + 1):
        for j in range(len(vi) + 1):
            if i and best[i - 1][j] >= best[i][j]:
                best[i][j], back[i][j] = best[i - 1][j], (i - 1, j, None)
            if j and best[i][j - 1] >= best[i][j]:
                best[i][j], back[i][j] = best[i][j - 1], (i, j - 1, None)
            for n, m in MOVES:
                if i < n or j < m:
                    continue
                score = similarity[en_spans[i - n, n]][vi_spans[j - m, m]]
                # Gain over the threshold, so a merge must beat the better single match.
                gain = best[i - n][j - m] + (score - min_score) * (n + m) / 2
                if score >= min_score and gain > best[i][j]:
                    best[i][j], back[i][j] = gain, (i - n, j - m, score)

    pairs, i, j = [], len(en), len(vi)
    while back[i][j] is not None:
        prev_i, prev_j, score = back[i][j]
        if score is not None:
            pairs.append(Pair(prev_i, " ".join(en[prev_i:i]), " ".join(vi[prev_j:j]), score))
        i, j = prev_i, prev_j
    return pairs[::-1]
