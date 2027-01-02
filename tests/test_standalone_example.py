"""The example for other programs must prepare its input exactly as this package does."""

import importlib.util
from pathlib import Path

import pytest

from envi import glossary, inputs
from envi.data.normalize import normalize
from envi.translate import soften_capitals

_PATH = Path(__file__).parents[1] / "examples" / "standalone.py"
_SPEC = importlib.util.spec_from_file_location("standalone", _PATH)
standalone = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(standalone)

LINES = [
    "I see the gate.", "It\u2019s \u201cover\u201d\u2026", "Fine\u2014keep it.", "Fine--keep it.", "Look\u2014",
    "\u2014No.", "From 1986\u20131990.", "Run --help now.", "  Too   many spaces. ", "GET OUT NOW!", "OK.",
]


@pytest.mark.parametrize("line", LINES)
def test_a_line_is_prepared_as_in_the_package(line):
    assert standalone.normalize(standalone.soften_capitals(line)) == normalize(soften_capitals(line))


@pytest.mark.parametrize(
    "text, style, previous",
    [
        ("I see the gate.", "neutral", []),
        ("You find the king.", "epic", ["We want a sword.", "They guard the gate.", "He takes some water."]),
        ("I see the gate. " * 100, "casual", ["We want a sword."]),
        ("We.", "rough", ["I see the gate. " * 40, "You see the king. " * 40]),
    ],
)
def test_the_model_gets_the_same_pieces(sp, text, style, previous):
    expected = [sp.id_to_piece(i) for i in inputs.encode_source(sp, text, style, previous)]
    assert standalone.source_pieces(sp, text, style, previous) == expected


@pytest.mark.parametrize(
    "text",
    ["The Wardens guard the Iron Gate.", "gate, GATE and the king's sword.", "Nothing here.", "The iron\u2019s hot."],
)
def test_the_model_gets_the_same_hints(sp, text):
    terms = [("gate", "cổng"), ("Iron Gate", "Cổng Sắt"), ("warden", "cai ngục"), ("king", "vua"), ("iron", "sắt")]
    matched = glossary.match(text, terms)
    expected = [sp.id_to_piece(i) for i in inputs.encode_source(sp, text, "epic", ["We."], glossary=matched)]
    assert standalone.source_pieces(sp, text, "epic", ["We."], terms) == expected


def test_hints_stop_at_their_limit(sp):
    terms = [(word, "cổng " * 30) for word in ("gate", "king", "sword", "water")]
    text = "gate king sword water " * 30
    expected = inputs.encode_source(sp, text, "neutral", ["We."], glossary=glossary.match(text, terms))
    assert standalone.source_pieces(sp, text, "neutral", ["We."], terms) == [sp.id_to_piece(i) for i in expected]


def test_tokens_are_hidden_from_the_model_and_put_back():
    masked, tokens = standalone.mask(r"Press <b>[Q]</b> to get {0}.")
    assert masked == "Press [1][2][3] to get [4]."
    assert standalone.unmask("Nhấn [1] [2] [3] để lấy [4].", tokens) == "Nhấn <b>[Q]</b> để lấy {0}."
    assert standalone.unmask("Nhấn [1] để lấy.", tokens) is None


class FakeModel(standalone.Model):
    def __init__(self, reply):
        self.reply, self.sent = reply, []

    def _run(self, text, style, previous, glossary):
        self.sent.append((text, list(previous)))
        return self.reply


def test_tags_around_the_line_stay_outside_and_a_lost_token_keeps_the_source():
    model = FakeModel("Ba năm sau")
    assert model.translate("<i>Three years later</i>", previous=["<b>Hi</b>"]) == "<i>Ba năm sau</i>"
    assert model.sent == [("Three years later", ["Hi"])]
    assert FakeModel("mất rồi").translate("Take {item} now.") == "Take {item} now."
    assert FakeModel("sai").translate("1990") == "1990"
