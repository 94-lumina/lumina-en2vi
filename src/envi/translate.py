"""Translate with an exported model."""

import logging
import re
from collections.abc import Sequence
from pathlib import Path

import ctranslate2
import sentencepiece as spm

from envi import glossary as glossaries
from envi import inputs
from envi.markup import PROTECTED, translate_keeping_tokens

logger = logging.getLogger(__name__)


def soften_capitals(text: str) -> str:
    """Sentence case for a line written all in capitals, which the model reads as noise."""
    words = re.findall(r"[^\W\d_]+", PROTECTED.sub(" ", text))
    shouted = words and all(word.isupper() for word in words) and (len(words) > 1 or len(words[0]) > 3)
    if not shouted:
        return text
    text = re.sub(r"\bi\b", "I", text.lower())
    return re.sub(r"[^\W\d_]", lambda letter: letter.group().upper(), text, count=1)


class Translator:
    def __init__(self, folder: Path, device: str = "cpu", compute_type: str = "int8", threads: int = 0):
        self._model = ctranslate2.Translator(str(folder), device=device, compute_type=compute_type, intra_threads=threads)
        self._sp = spm.SentencePieceProcessor(model_file=str(Path(folder) / inputs.TOKENIZER_FILE))

    def translate_batch(
        self,
        texts: Sequence[str],
        styles: Sequence[str] | None = None,
        previous: Sequence[Sequence[str]] | None = None,
        beam_size: int = 1,
        glossary: Sequence[tuple[str, str]] = (),
    ) -> list[str]:
        """Translate lines; placeholders and tags come out unchanged.

        Entries of `glossary` found in a line are passed to the model as term hints.
        """

        def model(lines, line_styles, contexts):
            return self._run_model(lines, line_styles, contexts, beam_size, glossary)

        outputs = translate_keeping_tokens(
            texts, styles or ["neutral"] * len(texts), previous or [()] * len(texts), model
        )
        for text, output in zip(texts, outputs):
            wanted = glossaries.match(PROTECTED.sub(" ", text), glossary)
            for target in glossaries.missing(output, wanted):
                logger.warning("glossary term %r missing from the translation of: %s", target, text)
        return outputs

    def _run_model(
        self,
        texts: Sequence[str],
        styles: Sequence[str],
        previous: Sequence[Sequence[str]],
        beam_size: int,
        glossary: Sequence[tuple[str, str]],
    ) -> list[str]:
        sources = [
            [
                self._sp.id_to_piece(i)
                for i in inputs.encode_source(
                    self._sp, soften_capitals(text), style, context,
                    glossary=glossaries.match(text, glossary),
                )
            ]
            for text, style, context in zip(texts, styles, previous)
        ]
        if not sources:
            return []
        results = self._model.translate_batch(
            sources, beam_size=beam_size, max_batch_size=32, max_decoding_length=inputs.MAX_TOKENS
        )
        return [self._sp.decode(result.hypotheses[0]) for result in results]
