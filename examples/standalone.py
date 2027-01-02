"""Use model.zip from your own program, with nothing but CTranslate2 and SentencePiece.

    pip install ctranslate2 sentencepiece
    python standalone.py [FOLDER_OF_THE_UNPACKED_MODEL]

Copy this file and adapt it. SRT files, joining sentences and a better fallback for markup are
in the `envi` package of the repository.
"""

import re
import sys
import unicodedata
from pathlib import Path

import ctranslate2
import sentencepiece as spm

STYLES = ["neutral", "casual", "formal", "rough", "epic", "older_male", "younger_to_male"]
MAX_TOKENS = 256
HINT_TOKENS = 128

_PUNCTUATION = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "…": "...", "\u200b": "", "\ufeff": ""})
_DASH = re.compile(r"\s*(?:[\u2013\u2014]+|(?<=\S)-{2,}|-{2,}(?!\S))\s*")
# {0}, {name}, %s, %1$s, <i>, </color>, [E], and a literal backslash-n.
TOKEN = re.compile(r"\{[^{}]*\}|%(?:\d+\$)?[sd]|</?[a-zA-Z][^<>]*>|\[[A-Z0-9]+\]|\\n")
_MASK = re.compile(r"\[(\d+)\]")


def _dash(match):
    text, start, end = match.string, match.start(), match.end()
    if start == 0:
        return "" if end == len(text) else "- "
    if end == len(text) or (text[start - 1].isdigit() and text[end].isdigit()):
        return "-"
    return " - "


def normalize(text):
    """The spelling and punctuation the model was trained on."""
    text = unicodedata.normalize("NFC", text).translate(_PUNCTUATION)
    return " ".join(_DASH.sub(_dash, " ".join(text.split())).split())


def soften_capitals(text):
    """A line all in capitals reads as noise to the model: put it in sentence case."""
    words = re.findall(r"[^\W\d_]+", TOKEN.sub(" ", text))
    if not (words and all(word.isupper() for word in words) and (len(words) > 1 or len(words[0]) > 3)):
        return text
    text = re.sub(r"\bi\b", "I", text.lower())
    return re.sub(r"[^\W\d_]", lambda letter: letter.group().upper(), text, count=1)


def match_glossary(text, glossary):
    """The (source, target) terms found in the line as whole words, longest first, in line order."""
    text = normalize(text)
    taken, found = [], []
    for source, target in sorted(glossary, key=lambda pair: len(pair[0]), reverse=True):
        words = r"\s+".join(map(re.escape, normalize(source).split()))
        for hit in re.finditer(rf"(?<!\w){words}(?:es|s|'s)?(?!\w)", text, re.IGNORECASE):
            if any(hit.start() < end and start < hit.end() for start, end in taken):
                continue
            taken.append(hit.span())
            if (source, target) not in [pair for _, pair in found]:
                found.append((hit.start(), (source, target)))
    return [pair for _, pair in sorted(found)]


def hint_pieces(sp, terms):
    """One <term> source = target for each entry, whole entries only."""
    block = []
    for source, target in terms:
        pieces = ["<term>", *sp.encode(normalize(f"{source} = {target}"), out_type=str)]
        if len(block) + len(pieces) > HINT_TOKENS:
            break
        block += pieces
    return block


def source_pieces(sp, text, style="neutral", previous=(), glossary=()):
    """<style> hints earlier_line <sep> earlier_line <sep> current_line </s>, at most 256 pieces."""
    if style not in STYLES:
        raise ValueError(f"unknown style: {style}")
    current = sp.encode(normalize(text), out_type=str)
    earlier = [sp.encode(normalize(line), out_type=str) for line in list(previous)[-2:]]
    hints = hint_pieces(sp, match_glossary(text, glossary))
    room = MAX_TOKENS - 2 - len(hints)
    while earlier and sum(len(line) + 1 for line in earlier) + len(current) > room:
        earlier.pop(0)
    body = [piece for line in earlier for piece in (*line, "<sep>")] + current[:room]
    return [f"<{style}>", *hints, *body, sp.id_to_piece(sp.eos_id())]


def mask(text):
    """The model loses markup, but carries [1], [2], ... over."""
    tokens = []

    def put(match):
        tokens.append(match.group())
        return f"[{len(tokens)}]"

    return TOKEN.sub(put, text), tokens


def unmask(output, tokens):
    """The tokens back in place, or None when the model lost or repeated one."""
    if sorted(int(n) for n in _MASK.findall(output)) != list(range(1, len(tokens) + 1)):
        return None
    parts = _MASK.split(output)  # text, number, text, ...
    for i in range(1, len(parts), 2):
        token = tokens[int(parts[i]) - 1]
        if token.startswith("</"):
            parts[i - 1] = parts[i - 1].rstrip()
        elif token.startswith("<"):
            parts[i + 1] = parts[i + 1].lstrip()
        parts[i] = token
    return "".join(parts)


class Model:
    def __init__(self, folder):
        self._translator = ctranslate2.Translator(str(folder), device="cpu", compute_type="int8")
        self._sp = spm.SentencePieceProcessor(model_file=str(Path(folder) / "spm.model"))

    def _run(self, text, style, previous, glossary):
        pieces = source_pieces(self._sp, soften_capitals(text), style, previous, glossary)
        result = self._translator.translate_batch([pieces], beam_size=1, max_decoding_length=MAX_TOKENS)  # 4: slower, often better
        return self._sp.decode(result[0].hypotheses[0])

    def translate(self, text, style="neutral", previous=(), glossary=()):
        """One line. `previous` holds up to two earlier English lines of the same scene,
        `glossary` (English, Vietnamese) terms to follow.
        """
        if not any(character.isalpha() for character in TOKEN.sub("", text)):
            return text
        prefix, suffix = "", ""
        # Tags around the whole line never reach the model.
        while (wrapped := re.fullmatch(r"(<(\w+)[^<>]*>)(.*)(</\2>)", text, re.DOTALL)) and not re.search(
            rf"</?{wrapped[2]}\b", wrapped[3]
        ):
            prefix, text, suffix = prefix + wrapped[1], wrapped[3], wrapped[4] + suffix
        masked, tokens = mask(text)
        output = self._run(masked, style, [TOKEN.sub("", line) for line in previous], glossary)
        if tokens:
            output = unmask(output, tokens)
            if output is None:
                return prefix + text + suffix  # untranslated is better than broken markup
        return prefix + output + suffix


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    beside = Path(__file__).parent  # model.zip puts this file next to the model
    default = beside if (beside / "model.bin").is_file() else "model"
    model = Model(sys.argv[1] if len(sys.argv) > 1 else default)
    print(model.translate("I've been waiting for you all night."))
    print(model.translate("Come with me, I'll show you the way.", style="epic"))
    print(model.translate("I gave it to your brother.", style="casual", previous=["Where is the key?"]))
    print(model.translate("Press <b>[E]</b> to open the door."))
    print(model.translate("The Warden is waiting.", glossary=[("Warden", "Giám Ngục")]))


if __name__ == "__main__":
    main()
