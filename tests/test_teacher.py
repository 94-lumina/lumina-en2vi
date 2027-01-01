"""Tests for the teacher prompt, context building and output cleaning."""

import csv

from envi.eval import prompts, runner


def test_context_is_the_two_previous_lines_of_the_same_scene():
    rows = [
        {"scene": "S1", "english": "a"},
        {"scene": "S1", "english": "b"},
        {"scene": "S1", "english": "c"},
        {"scene": "S1", "english": "d"},
        {"scene": "S2", "english": "e"},
    ]

    assert prompts.contexts(rows) == [[], ["a"], ["a", "b"], ["b", "c"], []]


def test_rows_without_a_scene_have_no_context():
    assert prompts.contexts([{"english": "a"}, {"english": "b"}]) == [[], []]


def test_prompt_carries_style_context_terms_and_line():
    content = prompts.build_messages("Rise.", "epic", ["Who goes there?"], [("Ember", "Tàn Lửa")])[0]["content"]

    assert "ta / ngươi" in content
    assert "Who goes there?" in content
    assert "Ember = Tàn Lửa" in content
    assert content.rstrip().endswith("Rise.")


def test_prompt_leaves_out_empty_sections():
    content = prompts.build_messages("Rise.", "neutral", [], [])[0]["content"]

    assert "Previous lines" not in content
    assert "Terms" not in content


def test_every_style_has_a_description():
    styles = {"neutral", "casual", "formal", "rough", "epic", "older_male", "younger_to_male"}

    assert set(prompts.STYLE_GUIDE) == styles


def test_clean_output_removes_wrappers_the_model_adds():
    assert prompts.clean_output('<think>hmm</think>\n"Đứng lên."\n') == "Đứng lên."
    assert prompts.clean_output("Đứng lên.\n\nNote: an explanation") == "Đứng lên."
    assert prompts.clean_output('Anh ấy nói "không".') == 'Anh ấy nói "không".'


def test_evaluate_scores_outputs_from_a_whole_set_translator(tmp_path):
    sets = tmp_path / "sets"
    sets.mkdir()
    with (sets / "one.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerows([["id", "style", "english", "vietnamese"], ["A1", "neutral", "Hi friend", "Chào bạn nhé"]])

    summary = runner.evaluate(lambda rows: ["Chào bạn nhé" for _ in rows], sets, tmp_path / "out")

    assert round(summary["sets"]["one"]["chrf"]) == 100
    assert (tmp_path / "out" / "one.csv").is_file()
