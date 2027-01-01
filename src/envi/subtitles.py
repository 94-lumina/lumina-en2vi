"""SRT files: cues are joined into sentences, translated, and split back. Times never change."""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from envi.markup import PROTECTED, split_frame

JOIN_GAP_MS = 1000  # a longer pause ends the sentence
CONTEXT_GAP_MS = 10000  # a longer pause starts a new scene
MAX_CUES = 3
LINE_WIDTH = 42
PUNCTUATION_BONUS = 12  # characters a split may move away from its target to follow punctuation

_TIMES = re.compile(r"^\s*(\d+):(\d\d):(\d\d)[,.](\d{1,3})\s*-->\s*(\d+):(\d\d):(\d\d)[,.](\d{1,3})")
_DASH = re.compile(r"^\s*[-\u2013\u2014](?!\d)\s*")
_SPEAKER = re.compile(r"^[A-Z][A-Z .']+:")
_MUSIC_START = re.compile(r"^[♪♫#\s]+")
_MUSIC_END = re.compile(r"[♪♫#\s]+$")
# A word for splitting: a tag or placeholder is never cut, spaces inside it included.
_WORD = re.compile(rf"(?:{PROTECTED.pattern}|\S)+")

# translate(texts, styles, previous) -> translations
Translate = Callable[[list[str], list[str], list[Sequence[str]]], list[str]]


@dataclass(frozen=True)
class Cue:
    head: str  # the number and timing lines, written back as they were
    start: int  # milliseconds
    end: int
    text: str


@dataclass(frozen=True)
class _Part:
    """The words of one cue without what surrounds them."""

    index: int
    prefix: str
    suffix: str
    lines: list[str]  # one per speaker


def _milliseconds(hours: str, minutes: str, seconds: str, fraction: str) -> int:
    return ((int(hours) * 60 + int(minutes)) * 60 + int(seconds)) * 1000 + int(fraction.ljust(3, "0"))


def parse_srt(text: str) -> list[Cue]:
    text = re.sub(r"\r+\n?", "\n", text.lstrip("\ufeff"))
    cues: list[Cue] = []
    line_number = 1
    for block in re.split(r"(\n(?:[ \t]*\n)+)", text):
        if not block.strip():
            line_number += block.count("\n")
            continue
        lines = block.strip("\n").split("\n")
        timing = next((i for i, line in enumerate(lines[:2]) if _TIMES.match(line)), None)
        if timing is None:
            if not cues:
                raise ValueError(f"no timing line in the block at line {line_number}: not an SRT file?")
            # A blank line inside a cue: the rest still belongs to it.
            cues[-1] = replace(cues[-1], text="\n".join(filter(None, [cues[-1].text, *lines])))
        else:
            times = _TIMES.match(lines[timing]).groups()
            cues.append(
                Cue(
                    "\n".join(lines[: timing + 1]),
                    _milliseconds(*times[:4]),
                    _milliseconds(*times[4:]),
                    "\n".join(lines[timing + 1 :]),
                )
            )
        line_number += block.count("\n")
    return cues


def render_srt(cues: Sequence[Cue]) -> str:
    return "\n\n".join(f"{cue.head}\n{cue.text}" if cue.text else cue.head for cue in cues) + "\n"


def _take_apart(index: int, text: str) -> _Part:
    prefix, body, suffix = split_frame(text.strip())
    if start := _MUSIC_START.match(body):
        prefix, body = prefix + start.group(), body[start.end() :]
    if end := _MUSIC_END.search(body):
        suffix, body = end.group() + suffix, body[: end.start()]

    has_words = any(character.isalpha() for character in PROTECTED.sub("", body))
    lines = [line.strip() for line in body.split("\n") if line.strip()] if has_words else []
    if len(lines) > 1 and sum(bool(_DASH.match(line)) for line in lines) > 1:
        speakers: list[str] = []
        for line in lines:
            if _DASH.match(line) or not speakers:
                speakers.append(line)
            else:
                speakers[-1] += " " + line
    else:
        speakers = [" ".join(lines)] if lines else []
    return _Part(index, prefix, suffix, speakers)


def _continues(before: _Part, after: _Part) -> bool:
    """Whether the sentence of one cue goes on in the next."""
    if len(before.lines) != 1 or len(after.lines) != 1:
        return False
    first, second = before.lines[0], after.lines[0]
    if _DASH.match(second) or _SPEAKER.match(second) or second.startswith(("(", "[")):
        return False
    end = PROTECTED.sub("", first).rstrip(" \"'\u201d\u2019")
    if end.endswith(("...", "\u2026")):
        rest = second.lstrip(" .\u2026")
        return second.startswith(("...", "\u2026")) or rest[:1].islower()
    return not end.endswith((".", "!", "?", ")", "]", "-", "\u2013", "\u2014"))


def _same_look(before: _Part, after: _Part) -> bool:
    """Lyrics stand alone, and italics or a screen position set a cue apart from plain ones."""
    looks = [(part.prefix.strip(), part.suffix.strip()) for part in (before, after)]
    return looks[0] == looks[1] and not any(note in side for side in looks[0] for note in "\u266a\u266b")


def _group(cues: Sequence[Cue]) -> list[list[_Part]]:
    groups: list[list[_Part]] = []
    for index, cue in enumerate(cues):
        part = _take_apart(index, cue.text)
        if not part.lines:
            continue
        last = groups[-1] if groups else None
        if (
            last
            and len(last) < MAX_CUES
            and last[-1].index == index - 1
            and cue.start - cues[index - 1].end <= JOIN_GAP_MS
            and _same_look(last[-1], part)
            and _continues(last[-1], part)
        ):
            last.append(part)
        else:
            groups.append([part])
    return groups


def split_text(text: str, weights: Sequence[int]) -> list[str]:
    """Cut at word boundaries into one part per weight, each about that share of the length."""
    if len(weights) == 1:
        return [text]
    words = _WORD.findall(text)
    if len(words) < len(weights):
        return [text] * len(weights)
    ends = [0]
    for word in words:
        ends.append(ends[-1] + len(word) + 1)

    cuts = [0]
    for number in range(1, len(weights)):
        target = ends[-1] * sum(weights[:number]) / (sum(weights) or 1)
        choices = range(cuts[-1] + 1, len(words) - (len(weights) - number) + 1)
        cuts.append(
            min(
                choices,
                key=lambda i: abs(ends[i] - target)
                - (PUNCTUATION_BONUS if words[i - 1].endswith((",", ".", ";", ":", "!", "?")) else 0),
            )
        )
    cuts.append(len(words))
    return [" ".join(words[a:b]) for a, b in zip(cuts, cuts[1:])]


def _wrap(text: str) -> str:
    if len(PROTECTED.sub("", text)) <= LINE_WIDTH or len(_WORD.findall(text)) < 2:
        return text
    return "\n".join(split_text(text, [1, 1]))


def translate_cues(cues: Sequence[Cue], style: str, translate: Translate) -> list[Cue]:
    groups = _group(cues)
    texts: list[str] = []
    previous: list[list[str]] = []
    context: list[str] = []
    last_end = None
    for group in groups:
        if last_end is not None and cues[group[0].index].start - last_end > CONTEXT_GAP_MS:
            context = []
        last_end = cues[group[-1].index].end
        if len(group) > 1:
            units = [" ".join(part.lines[0] for part in group)]
        else:
            units = [_DASH.sub("", line) for line in group[0].lines]
        for unit in units:
            texts.append(unit)
            previous.append(context[-2:])
            context.append(unit)

    outputs = iter(translate(texts, [style] * len(texts), previous) if texts else [])
    translated = [cue.text for cue in cues]
    for group in groups:
        if len(group) > 1:
            pieces = split_text(next(outputs), [len(part.lines[0]) for part in group])
            for part, piece in zip(group, pieces):
                translated[part.index] = part.prefix + _wrap(piece) + part.suffix
            continue
        [part] = group
        lines = []
        for line in part.lines:
            dash = "- " if _DASH.match(line) else ""
            output = dash + next(outputs)
            lines.append(output if len(part.lines) > 1 else _wrap(output))
        translated[part.index] = part.prefix + "\n".join(lines) + part.suffix
    return [replace(cue, text=text) for cue, text in zip(cues, translated)]
