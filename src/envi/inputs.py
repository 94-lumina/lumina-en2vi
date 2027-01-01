"""Turn text into model ids, the same way in training and at inference.

Source: <style> previous_line_2 <sep> previous_line_1 <sep> current_line </s>
"""

from collections.abc import Sequence

import sentencepiece as spm

from envi.data.normalize import normalize
from envi.data.tokenizer import STYLES

TOKENIZER_FILE = "spm.model"  # its name in an exported model folder
MAX_TOKENS = 256
CONTEXT_LINES = 2


def encode_text(sp: spm.SentencePieceProcessor, text: str) -> list[int]:
    return sp.encode(normalize(text))


def assemble(
    sp: spm.SentencePieceProcessor,
    style: str,
    previous: Sequence[Sequence[int]],
    current: Sequence[int],
    limit: int = MAX_TOKENS,
) -> list[int]:
    """Source ids from already encoded lines. Too long, the oldest context goes first."""
    if style not in STYLES:
        raise ValueError(f"unknown style: {style}")
    sep = sp.piece_to_id("<sep>")
    previous = list(previous)[-CONTEXT_LINES:]
    room = limit - 2  # the tag and the end
    while previous and sum(len(line) + 1 for line in previous) + len(current) > room:
        previous.pop(0)
    body = [i for line in previous for i in (*line, sep)] + list(current[:room])
    return [sp.piece_to_id(f"<{style}>"), *body, sp.eos_id()]


def encode_source(
    sp: spm.SentencePieceProcessor,
    text: str,
    style: str = "neutral",
    previous: Sequence[str] = (),
    limit: int = MAX_TOKENS,
) -> list[int]:
    return assemble(sp, style, [encode_text(sp, line) for line in previous], encode_text(sp, text), limit)


def encode_target(sp: spm.SentencePieceProcessor, text: str, limit: int = MAX_TOKENS) -> list[int]:
    return [*encode_text(sp, text)[: limit - 1], sp.eos_id()]
