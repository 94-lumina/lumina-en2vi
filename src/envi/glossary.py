"""A user's glossary: `source = target` entries that become term hints."""

import re
from collections.abc import Sequence
from pathlib import Path

from envi.data.normalize import normalize

Pairs = Sequence[tuple[str, str]]


def load(path: Path) -> list[tuple[str, str]]:
    """Read one `source = target` entry a line; blank lines and `#` comments are skipped."""
    pairs = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        source, separator, target = (part.strip() for part in line.partition("="))
        if not (source and separator and target) or "=" in target:
            raise ValueError(f"line {number}: expected `source = target`, got {line!r}")
        pairs.append((source, target))
    return pairs


def pattern(term: str) -> re.Pattern:
    """The term as whole words, in any case, also in the plural or possessive."""
    words = r"\s+".join(map(re.escape, normalize(term).split()))
    return re.compile(rf"(?<!\w){words}(?:es|s|'s)?(?!\w)", re.IGNORECASE)


def match(text: str, glossary: Pairs) -> list[tuple[str, str]]:
    """The entries found in a line, in the order of the line. Longer terms are taken first."""
    text = normalize(text)
    taken, found = [], []
    for source, target in sorted(glossary, key=lambda pair: len(pair[0]), reverse=True):
        for hit in pattern(source).finditer(text):
            if any(hit.start() < end and start < hit.end() for start, end in taken):
                continue
            taken.append(hit.span())
            if (source, target) not in [pair for _, pair in found]:
                found.append((hit.start(), (source, target)))
    return [pair for _, pair in sorted(found)]


def missing(output: str, pairs: Pairs) -> list[str]:
    """The requested targets that the translation does not hold."""
    text = normalize(output).casefold()
    return [target for _, target in pairs if normalize(target).casefold() not in text]
