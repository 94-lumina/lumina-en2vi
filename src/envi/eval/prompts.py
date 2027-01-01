"""Prompt for a teacher model, and cleanup of what it returns."""

import re
from collections.abc import Sequence

CONTEXT_LINES = 2

STYLE_GUIDE = {
    "neutral": "Neutral: the speaker says tôi, the listener is bạn.",
    "casual": "Casual talk between friends: mình / cậu.",
    "formal": "Formal and polite: tôi / ông, bà, quý vị; anh, chị at work.",
    "rough": "Rough, hostile or very close: tao / mày.",
    "epic": "Epic fantasy, slightly archaic but not heavy: ta / ngươi; thần or tôi to a lord (ngài, chúa công).",
    "older_male": "An older man speaking to his younger partner: he says anh and calls the listener em.",
    "younger_to_male": "A younger person speaking to an older man: the speaker says em and calls him anh.",
}


def contexts(rows: Sequence[dict]) -> list[list[str]]:
    """Previous English lines of the same scene, for each row."""
    result = []
    for index, row in enumerate(rows):
        scene = row.get("scene")
        previous = rows[max(0, index - CONTEXT_LINES) : index]
        result.append([other["english"] for other in previous if scene and other.get("scene") == scene])
    return result


def build_messages(
    line: str, style: str, context: Sequence[str], glossary: Sequence[tuple[str, str]]
) -> list[dict[str, str]]:
    parts = [
        "Translate one English subtitle line into natural spoken Vietnamese.",
        f"Style: {STYLE_GUIDE[style]}",
        "Keep placeholders and tags such as {0}, %s, <i>, [E] and \\n unchanged.",
        "Keep proper names in English. If the line is cut off, do not complete it.",
        "Reply with the Vietnamese translation only.",
    ]
    if glossary:
        terms = "; ".join(f"{source} = {target}" for source, target in glossary)
        parts.append(f"Terms you must use: {terms}")
    if context:
        parts.append("Previous lines (context only, do not translate):\n" + "\n".join(context))
    parts.append(f"Line to translate:\n{line}")
    return [{"role": "user", "content": "\n".join(parts)}]


def clean_output(text: str) -> str:
    """Drop reasoning blocks, explanations after the first line, and wrapping quotes."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    line = text.split("\n", 1)[0].strip()
    for opening, closing in ('""', "“”"):
        inner = line[1:-1]
        if line.startswith(opening) and line.endswith(closing) and opening not in inner and closing not in inner:
            return inner.strip()
    return line
