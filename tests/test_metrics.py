"""Tests for the evaluation metrics."""

import unicodedata

import pytest

from envi.eval import metrics


def row(vietnamese, english="x", style="neutral", glossary=None):
    data = {"english": english, "vietnamese": vietnamese, "style": style}
    if glossary:
        data["glossary"] = glossary
    return data


def test_perfect_output_scores_100():
    rows = [row("Tôi đang đợi bạn ở đây."), row("Trời hôm nay đẹp quá.")]

    result = metrics.score_set(rows, [r["vietnamese"] for r in rows])

    assert result["lines"] == 2
    assert result["chrf"] == pytest.approx(100)
    assert result["bleu"] == pytest.approx(100)


def test_output_is_compared_after_unicode_normalization():
    rows = [row("Đợi tôi một chút nhé.")]
    decomposed = [unicodedata.normalize("NFD", rows[0]["vietnamese"])]

    assert metrics.score_set(rows, decomposed)["chrf"] == pytest.approx(100)


def test_chrf_is_reported_per_style():
    rows = [row("Tao đợi mày.", style="rough"), row("Ta đợi ngươi.", style="epic")]

    by_style = metrics.score_set(rows, ["Tao đợi mày.", "xyz"])["chrf_by_style"]

    assert by_style["rough"] == pytest.approx(100)
    assert by_style["epic"] < 10


def test_token_preservation_counts_only_lines_with_tokens():
    rows = [
        row("", english="You found {0} coins."),
        row("", english="<i>Later</i>"),
        row("", english="Press [E] now"),
        row("", english="No markup here"),
    ]
    outputs = ["Bạn tìm được {0} xu.", "<i>Sau đó", "Nhấn [E] và [E]", "Không có"]

    assert metrics.token_preservation(rows, outputs) == pytest.approx(1 / 3)


def test_term_accuracy_counts_each_requested_term_ignoring_case():
    rows = [row("", glossary="Ember=Tàn Lửa; Grace=Ân Điển")]

    assert metrics.term_accuracy(rows, ["tàn lửa đã tắt"]) == pytest.approx(0.5)


def test_scores_that_do_not_apply_are_none():
    rows = [row("a")]

    assert metrics.token_preservation(rows, ["a"]) is None
    assert metrics.term_accuracy(rows, ["a"]) is None


def test_output_count_must_match():
    with pytest.raises(ValueError):
        metrics.score_set([row("a")], [])


def test_percentile_uses_the_nearest_rank():
    values = list(range(1, 101))

    assert metrics.percentile(values, 50) == 50
    assert metrics.percentile(values, 95) == 95
    assert metrics.percentile([7], 95) == 7


def test_load_rows_reads_a_csv_with_bom(tmp_path):
    path = tmp_path / "set.csv"
    path.write_text("english,vietnamese,style\nHi,Chào,neutral\n", encoding="utf-8-sig")

    assert metrics.load_rows(path) == [{"english": "Hi", "vietnamese": "Chào", "style": "neutral"}]


def test_both_spellings_of_a_tone_count_as_the_same():
    rows = [row("Hoà bình và thuỷ chung mãi mãi.", glossary="peace = hoà bình")]

    result = metrics.score_set(rows, ["Hòa bình và thủy chung mãi mãi."])

    assert result["chrf"] == pytest.approx(100) and result["term_accuracy"] == 1
