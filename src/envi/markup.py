"""Placeholders and tags that a translation must carry over unchanged."""

import logging
import re
from collections.abc import Callable, Sequence

logger = logging.getLogger(__name__)

# {0}, {name}, {\an8}, %s, %1$s, <i>, </color>, [E], and a literal backslash-n.
PROTECTED = re.compile(r"\{[^{}]*\}|%(?:\d+\$)?[sd]|</?[a-zA-Z][^<>]*>|\[[A-Z0-9]+\]|\\n")

# The model carries "[1]" over reliably, and almost none of the markup as written.
_MASK = re.compile(r"\[(\d+)\]")
_OVERRIDE = re.compile(r"^\{\\[^{}]*\}\s*")
_OPENING = re.compile(r"^<([a-zA-Z]+)[^<>]*>\s*")
_LETTER = re.compile(r"[^\W\d_]")

# translate(texts, styles, previous) -> translations
Translate = Callable[[list[str], list[str], list[Sequence[str]]], list[str]]


def split_frame(text: str) -> tuple[str, str, str]:
    """Cut off what surrounds the whole line, so the model never has to place it."""
    prefix, suffix = "", ""
    while True:
        if override := _OVERRIDE.match(text):
            prefix, text = prefix + override.group(), text[override.end() :]
            continue
        opening = _OPENING.match(text)
        if not opening:
            break
        name = opening.group(1)
        closing = re.search(rf"\s*</{name}>$", text)
        inner = text[opening.end() : closing.start()] if closing else ""
        if not closing or re.search(rf"</?{name}\b", inner):
            break
        prefix, suffix, text = prefix + opening.group(), closing.group() + suffix, inner
    return prefix, text, suffix


def _mask(text: str) -> tuple[str, list[str]]:
    tokens: list[str] = []

    def put(match: re.Match) -> str:
        tokens.append(match.group())
        return f"[{len(tokens)}]"

    return PROTECTED.sub(put, text), tokens


def _restore(output: str, source: str, tokens: list[str]) -> str | None:
    """The output with its tokens back, or None when the model lost, repeated or swapped one."""
    found = [int(number) for number in _MASK.findall(output)]
    if sorted(found) != list(range(1, len(tokens) + 1)):
        return None
    opened: dict[str, list[int]] = {}
    for position, number in enumerate(found):
        tag = re.match(r"<(/?)([a-zA-Z]+)", tokens[number - 1])
        if not tag:
            continue
        if not tag.group(1):
            opened.setdefault(tag.group(2), []).append(position)
        elif not opened.get(tag.group(2)):
            return None
        else:
            opened[tag.group(2)].pop()

    # One pass: a restored token such as "[2]" must not be read as a mask again.
    parts = _MASK.split(output)  # text, number, text, ..., number, text
    for index in range(1, len(parts), 2):
        number = int(parts[index])
        token = tokens[number - 1]
        if token == "\\n":
            strip_before = not re.search(r"\s\[%d\]" % number, source)
            strip_after = not re.search(r"\[%d\]\s" % number, source)
        else:
            strip_before = token.startswith("</")
            strip_after = token.startswith("<") and not strip_before
        if strip_before:
            parts[index - 1] = parts[index - 1].rstrip()
        if strip_after:
            parts[index + 1] = parts[index + 1].lstrip()
        parts[index] = token
    return "".join(parts)


def _translate_around(text: str, style: str, previous: Sequence[str], translate: Translate) -> str:
    """Translate only the words between the tokens. Reads worse, but cannot damage a token."""
    tokens = PROTECTED.findall(text)
    parts = PROTECTED.split(text)
    wanted = [i for i, part in enumerate(parts) if _LETTER.search(part)]
    outputs = translate([parts[i].strip() for i in wanted], [style] * len(wanted), [previous] * len(wanted))
    for i, output in zip(wanted, outputs):
        lead = parts[i][: len(parts[i]) - len(parts[i].lstrip())]
        trail = parts[i][len(parts[i].rstrip()) :]
        parts[i] = lead + output + trail
    return "".join(part + token for part, token in zip(parts, [*tokens, ""]))


def translate_keeping_tokens(
    texts: Sequence[str], styles: Sequence[str], previous: Sequence[Sequence[str]], translate: Translate
) -> list[str]:
    """Translate lines so that every placeholder and tag comes out exactly as it went in."""
    previous = [[PROTECTED.sub("", line) for line in context] for context in previous]
    results = list(texts)
    jobs = []
    for index, text in enumerate(texts):
        if not _LETTER.search(PROTECTED.sub("", text)):
            continue  # nothing to translate, and the model would make something up
        if not PROTECTED.search(text):
            jobs.append((index, "", text, "", text, []))
        else:
            prefix, body, suffix = split_frame(text)
            masked, tokens = _mask(body)
            jobs.append((index, prefix, body, suffix, masked, tokens))
    if not jobs:
        return results

    outputs = translate([job[4] for job in jobs], [styles[job[0]] for job in jobs], [previous[job[0]] for job in jobs])
    for (index, prefix, body, suffix, masked, tokens), output in zip(jobs, outputs):
        if tokens:
            output = _restore(output, masked, tokens)
            if output is None:
                logger.warning("markup kept by translating around it: %s", texts[index])
                output = _translate_around(body, styles[index], previous[index], translate)
        results[index] = prefix + output + suffix
    return results


def protected_tokens(text: str) -> list[str]:
    """All protected tokens in the text, sorted so two texts can be compared."""
    return sorted(PROTECTED.findall(text))


def parse_glossary(value: str) -> list[tuple[str, str]]:
    """Parse "source = target; source = target" into pairs."""
    pairs = []
    for entry in value.split(";"):
        source, separator, target = entry.partition("=")
        if not separator or "=" in target:
            raise ValueError(f"bad glossary entry: {entry!r}")
        pairs.append((source.strip(), target.strip()))
    return pairs
