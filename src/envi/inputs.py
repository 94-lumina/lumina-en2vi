"""Turn text into model ids, the same way in training and at inference.

Source: <style> [<term> source = target]... previous_line_2 <sep> previous_line_1 <sep> current_line </s>
"""

from collections.abc import Sequence

import sentencepiece as spm

from envi.data.normalize import normalize
from envi.data.tokenizer import STYLES

TOKENIZER_FILE = "spm.model"  # its name in an exported model folder
MAX_TOKENS = 256
CONTEXT_LINES = 2
HINT_TOKENS = 128  # hints never crowd out the line itself


def encode_text(sp: spm.SentencePieceProcessor, text: str) -> list[int]:
    return sp.encode(normalize(text))


def encode_hints(
    sp: spm.SentencePieceProcessor, pairs: Sequence[Sequence[str]], limit: int = HINT_TOKENS
) -> list[int]:
    """One `<term> source = target` per entry, in the order given, as far as they fit."""
    tag = sp.piece_to_id("<term>")
    block: list[int] = []
    for source, target in pairs:
        ids = [tag, *encode_text(sp, f"{source} = {target}")]
        if len(block) + len(ids) > limit:
            break
        block += ids
    return block


def assemble(
    sp: spm.SentencePieceProcessor,
    style: str,
    previous: Sequence[Sequence[int]],
    current: Sequence[int],
    limit: int = MAX_TOKENS,
    hints: Sequence[int] = (),
) -> list[int]:
    """Source ids from already encoded lines. Too long, the oldest context goes first."""
    if style not in STYLES:
        raise ValueError(f"unknown style: {style}")
    sep = sp.piece_to_id("<sep>")
    previous = list(previous)[-CONTEXT_LINES:]
    room = limit - 2 - len(hints)  # the tag and the end
    while previous and sum(len(line) + 1 for line in previous) + len(current) > room:
        previous.pop(0)
    body = [i for line in previous for i in (*line, sep)] + list(current[:room])
    return [sp.piece_to_id(f"<{style}>"), *hints, *body, sp.eos_id()]


def encode_source(
    sp: spm.SentencePieceProcessor,
    text: str,
    style: str = "neutral",
    previous: Sequence[str] = (),
    limit: int = MAX_TOKENS,
    glossary: Sequence[Sequence[str]] = (),
) -> list[int]:
    """`glossary` holds only the entries found in the line."""
    return assemble(
        sp, style, [encode_text(sp, line) for line in previous], encode_text(sp, text), limit,
        encode_hints(sp, glossary),
    )


def encode_target(sp: spm.SentencePieceProcessor, text: str, limit: int = MAX_TOKENS) -> list[int]:
    return [*encode_text(sp, text)[: limit - 1], sp.eos_id()]
