"""Training lines with term hints, made from lines already there.

A slot is a place in a line that a term can be named for: a name kept in both languages, or a
short pair from the translated lines found on both sides. Most hinted lines get another term in
the slot, on both sides, so that the model has to follow the hint.
"""

import csv
import random
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from envi.data.normalize import normalize
from envi.markup import parse_glossary

# Not sentence-initial, so that it is a name and not just the first word.
_NAME = re.compile(r"(?<=[a-z,;:] )[A-Z][a-z]{2,}(?: [A-Z][a-z]+)*")
_TERM = re.compile(r"[^\W\d_]+(?:[ -][^\W\d_]+)*")
_NOT_A_TERM = {"a", "an", "the", "to", "be", "i", "you", "he", "she", "it", "we", "they", "do", "not"}
EN_WORDS, VI_WORDS = 2, 4
TWO_TERMS = 0.25  # share of hinted lines with a second term
NAME_DRAWS = 0.3  # share of terms swapped into a name slot that are names kept in English
COMPOUND_DRAWS = 0.4  # share of swapped-in terms made of two words, as game terms are
# The word lists hold many adjectives, which make no sense where a thing is named.
_ADJECTIVE = re.compile(r"(less|ly|ful|ous|ive|able|ible|born|bound|ed|ing)$", re.IGNORECASE)
_ADJECTIVE_VI = {"không", "vô", "thiếu", "bị", "đầy", "sinh", "ràng", "đáng", "có", "rất", "hay", "dễ", "khó"}


def _whole(term: str) -> re.Pattern:
    return re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE)


def _is_held(text: str, excluded: Iterable[str]) -> bool:
    return any(_whole(term).search(text) for term in excluded)


def _names(record: dict) -> list[str]:
    return [name for name in dict.fromkeys(_NAME.findall(record["en"])) if _whole(name).search(record["vi"])]


def held_terms(testsets: Path) -> set[str]:
    """Terms the test sets measure as unseen, so they must not be trained as terms."""
    held = set()
    with (Path(testsets) / "glossary.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            held |= {side for pair in parse_glossary(row["glossary"]) for side in pair}
    probe = Path(testsets) / "probe.csv"
    if probe.exists():
        with probe.open(encoding="utf-8-sig", newline="") as handle:
            held |= {row["term"] for row in csv.DictReader(handle) if row["held_out"] == "yes"}
    return {normalize(term).casefold() for term in held if term}


@dataclass(frozen=True)
class Pool:
    words: list[tuple[str, str]]
    names: list[str]
    excluded: frozenset[str]
    targets: dict[str, list[str]]  # lower-case English term -> its Vietnamese terms

    @classmethod
    def build(cls, translated: Iterable[dict], lines: Iterable[dict], excluded: Iterable[str] = ()) -> "Pool":
        """`translated` gives the word pairs, all `lines` give the names."""
        excluded = frozenset(excluded)
        words: dict[str, tuple[str, str]] = {}
        for record in translated:
            en, vi = record["en"].rstrip(".!?"), record["vi"].rstrip(".!?")
            parts = en.lower().split()
            if not (_TERM.fullmatch(en) and _TERM.fullmatch(vi)) or len(parts) > EN_WORDS:
                continue
            if len(vi.split()) > VI_WORDS or parts[0] in _NOT_A_TERM or _is_held(f"{en} | {vi}", excluded):
                continue
            if _ADJECTIVE.search(en) or vi.split()[0].lower() in _ADJECTIVE_VI:
                continue
            words.setdefault(en.lower(), (en, vi))
        names = dict.fromkeys(
            name for record in lines for name in _names(record) if not _is_held(name, excluded)
        )
        targets = {key: [vi] for key, (_, vi) in words.items()}
        return cls(list(words.values()), list(names), excluded, targets)

    def draw(self, rng: random.Random, named: bool) -> tuple[str, str] | None:
        """A term for a slot; a name fits only where a name stood."""
        if named and self.names and (not self.words or rng.random() < NAME_DRAWS):
            name = rng.choice(self.names)
            return name, name
        if not self.words:
            return None
        en, vi = rng.choice(self.words)
        if " " not in en and rng.random() < COMPOUND_DRAWS:
            other_en, other_vi = rng.choice(self.words)
            held = _is_held(f"{en} {other_en} | {other_vi} {vi}", self.excluded)
            if " " not in other_en and other_en.lower() != en.lower() and not held:
                # Vietnamese puts the head first: "Dragon Crown" is "Vương miện Rồng".
                title = other_en[0].isupper()
                return (
                    f"{en} {other_en[0].upper() if title else other_en[0].lower()}{other_en[1:]}",
                    f"{other_vi} {vi[0].upper() if title else vi[0].lower()}{vi[1:]}",
                )
        return en, vi


def slots(record: dict, pool: Pool) -> list[tuple[str, str, bool]]:
    """(English, Vietnamese, is a name) for every place a term can be named."""
    found = [(name, name, True) for name in _names(record) if not _is_held(name, pool.excluded)]
    words = re.findall(r"[^\W\d_]+", record["en"])
    grams = dict.fromkeys(words + [f"{a} {b}" for a, b in zip(words, words[1:])])
    for gram in grams:
        for vi in pool.targets.get(gram.lower(), ()):
            if _whole(gram).search(record["en"]) and _whole(vi).search(record["vi"]):
                found.append((gram, vi, False))
    return found


def _replace(text: str, old: str, new: str) -> str:
    """`new` in place of `old`, capitalised as `old` was where it stood."""

    def put(match: re.Match) -> str:
        first = new[0].upper() if match.group()[0].isupper() else new[0].lower()
        return first + new[1:]

    return _whole(old).sub(put, text)


def add(record: dict, pool: Pool, rng: random.Random, swap: float = 0.7) -> dict | None:
    """The record with one or two term hints, or None when it has no slot."""
    found = slots(record, pool)
    if not found:
        return None
    rng.shuffle(found)
    wanted = 2 if rng.random() < TWO_TERMS else 1
    made, terms, used = dict(record), [], []
    for en, vi, named in found:
        # Two slots must not share words.
        if any(_whole(en).search(other) or _whole(other).search(en) for other in used):
            continue
        used.append(en)
        drawn = pool.draw(rng, named) if rng.random() < swap else None
        if drawn and not _whole(drawn[0]).search(made["en"]):
            new_en, new_vi = drawn
            before = made
            made = dict(made)
            made["en"] = _replace(made["en"], en, new_en)
            made["vi"] = _replace(made["vi"], vi, new_vi)
            made["prev"] = [_replace(line, en, new_en) for line in made.get("prev", [])]
            # A later swap must not write over a term that is already hinted.
            if all(_whole(a).search(made["en"]) and _whole(b).search(made["vi"]) for a, b in terms):
                terms.append([new_en, new_vi])
            else:
                made = before
        else:
            terms.append([en, vi])
        if len(terms) == wanted:
            break
    made["terms"] = terms
    return made
