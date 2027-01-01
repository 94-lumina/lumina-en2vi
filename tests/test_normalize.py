"""Tests for text normalization shared by training data and evaluation."""

import unicodedata

import pytest

from envi.data.normalize import match_key, normalize


@pytest.mark.parametrize(
    "raw, clean",
    [
        ("Hoà bình, thuỷ triều, khoẻ.", "Hòa bình, thủy triều, khỏe."),
        ("HOÀ", "HÒA"),
        ("Hoàn toàn quỳ xuống, quý vị.", "Hoàn toàn quỳ xuống, quý vị."),
        ("“Đi”… ‘đi’", "\"Đi\"... 'đi'"),
        ("  hai   khoảng\u00a0trắng\u200b ", "hai khoảng trắng"),
    ],
)
def test_normalize(raw, clean):
    assert normalize(raw) == clean


def test_normalize_composes_decomposed_letters():
    assert normalize(unicodedata.normalize("NFD", "Đường về")) == "Đường về"


def test_match_key_ignores_case_and_punctuation():
    assert match_key("About what?") == match_key("about, what") == "about what"
    assert match_key("I'm here.") != match_key("I am here.")


@pytest.mark.parametrize(("raw", "clean"), [
    ("Wait\u2014stop.", "Wait - stop."),
    ("Wait \u2014 stop.", "Wait - stop."),
    ("Wait \u2013 stop.", "Wait - stop."),
    ("Wait - stop.", "Wait - stop."),
    ("Wait--stop.", "Wait - stop."),
    ("Wait -- stop.", "Wait - stop."),
    # A line cut off, or opening with a dash.
    ("But I\u2014", "But I-"),
    ("But I --", "But I-"),
    ("\u2014 Yes.", "- Yes."),
    # Not punctuation between words.
    ("the A-rank scout", "the A-rank scout"),
    ("1986\u20131990", "1986-1990"),
    ("run it with --help", "run it with --help"),
])
def test_dashes_are_written_one_way(raw, clean):
    assert normalize(raw) == clean
    assert normalize(clean) == clean
