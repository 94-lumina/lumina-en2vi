"""One spelling and punctuation convention for training data and for scoring."""

import re
import unicodedata

# Put the tone on the first vowel of a final oa, oe, uy ("hòa", not "hoà"). After q the u is
# part of the consonant, so "quỳ" and "quý" stay as they are.
_TONES = "\u0300\u0301\u0309\u0303\u0323"
_MOVED = {}
for first, second in (("o", "a"), ("o", "e"), ("u", "y")):
    for tone in _TONES:
        for a, b in ((first, second), (first.upper(), second.upper()), (first.upper(), second)):
            old = a + unicodedata.normalize("NFC", b + tone)
            _MOVED[old] = unicodedata.normalize("NFC", a + tone) + b
_TONE_PLACE = re.compile(rf"(?<![qQ])(?:{'|'.join(_MOVED)})(?!\w)")
_PUNCTUATION = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "…": "...", "\u200b": "", "\ufeff": ""})

# A dash as punctuation: a long one, or two hyphens that do not open an option such as --help.
_DASH = re.compile(r"\s*(?:[\u2013\u2014]+|(?<=\S)-{2,}|-{2,}(?!\S))\s*")


def _dash(match: re.Match) -> str:
    """One spelling: spaced between words, closed in a number range and where a line is cut off."""
    text, start, end = match.string, match.start(), match.end()
    if start == 0:
        return "" if end == len(text) else "- "
    if end == len(text) or (text[start - 1].isdigit() and text[end].isdigit()):
        return "-"
    return " - "


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(_PUNCTUATION)
    text = _TONE_PLACE.sub(lambda match: _MOVED[match.group()], text)
    return " ".join(_DASH.sub(_dash, " ".join(text.split())).split())


def match_key(text: str) -> str:
    """The words of a line only, for finding the same line written differently."""
    return " ".join(re.findall(r"\w+(?:'\w+)*", normalize(text).lower()))
