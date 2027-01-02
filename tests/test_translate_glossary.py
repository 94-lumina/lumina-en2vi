"""Term hints at translation time."""

import logging

from envi import inputs
from envi.eval.exported import translate_rows
from envi.onnx_model import OnnxTranslator
from envi.translate import Translator


class Stub(Translator):
    def __init__(self, output):
        self.output = output

    def _run_model(self, texts, styles, previous, beam_size, glossary):
        return [self.output] * len(texts)


def test_a_requested_term_missing_from_the_translation_is_reported(caplog):
    terms = [("warden", "cai ngục"), ("sword", "kiếm")]
    with caplog.at_level(logging.WARNING):
        Stub("Cai ngục đến.").translate_batch(["The Warden is here."], glossary=terms)
    assert not caplog.records
    with caplog.at_level(logging.WARNING):
        Stub("Nó đến.").translate_batch(["The Warden is here."], glossary=terms)
    assert "cai ngục" in caplog.text and "kiếm" not in caplog.text


def test_the_onnx_translator_passes_the_hints_too(sp):
    class Net:
        def generate(self, ids):
            self.ids = ids
            return []

    translator = OnnxTranslator.__new__(OnnxTranslator)
    translator._sp, translator._net = sp, Net()
    terms = [("gate", "cổng"), ("sword", "kiếm")]
    translator.translate_batch(["I see the gate."], glossary=terms)
    assert translator._net.ids == inputs.encode_source(sp, "I see the gate.", glossary=terms[:1])


def test_scoring_gives_each_row_its_own_terms():
    class Recorder:
        calls = []

        def translate_batch(self, texts, styles, previous, glossary=()):
            self.calls.append((texts, list(glossary)))
            return ["x"] * len(texts)

    rows = [
        {"english": "The gate.", "style": "epic", "glossary": "gate=cổng"},
        {"english": "The king.", "style": "neutral", "glossary": ""},
    ]
    assert translate_rows(Recorder(), rows) == ["x", "x"]
    assert Recorder.calls == [(["The gate."], [("gate", "cổng")]), (["The king."], [])]
