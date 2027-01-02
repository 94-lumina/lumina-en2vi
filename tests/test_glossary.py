"""User glossaries and the term hints made from them."""

import pytest

from envi import glossary, inputs

TERMS = [("Warden", "Người Canh Ải"), ("jump gate", "cổng nhảy"), ("gate", "cổng"), ("ash", "tro")]


def test_a_hint_block_is_one_term_tag_per_entry(sp):
    term = sp.piece_to_id("<term>")
    assert inputs.encode_hints(sp, [("sword", "kiếm"), ("king", "vua")]) == [
        term, *sp.encode("sword = kiếm"), term, *sp.encode("king = vua"),
    ]
    assert inputs.encode_hints(sp, []) == []


def test_hints_that_do_not_fit_are_left_out_whole(sp):
    one = inputs.encode_hints(sp, [("sword", "kiếm")])
    assert inputs.encode_hints(sp, [("sword", "kiếm"), ("king", "vua")], limit=len(one) + 1) == one


def test_hints_come_between_the_style_and_the_context(sp):
    plain = inputs.encode_source(sp, "Run!", "epic", ["We."])
    got = inputs.encode_source(sp, "Run!", "epic", ["We."], glossary=[("Run", "Chạy")])
    assert got == [plain[0], *inputs.encode_hints(sp, [("Run", "Chạy")]), *plain[1:]]


def test_context_is_dropped_before_hints(sp):
    alone = inputs.encode_source(sp, "Run!", glossary=[("Run", "Chạy")])
    got = inputs.encode_source(sp, "Run!", previous=["We want a sword. " * 40], limit=len(alone), glossary=[("Run", "Chạy")])
    assert got == alone


@pytest.mark.parametrize("line", ["Speak to the Warden.", "speak to the warden", "The WARDENS are here.",
                                  "The Warden's sword."])
def test_a_term_matches_whole_words_in_any_case_and_number(line):
    assert glossary.match(line, TERMS) == [("Warden", "Người Canh Ải")]


def test_a_term_inside_another_word_does_not_match():
    assert glossary.match("Wash the gateway.", TERMS) == []


def test_the_longest_term_wins_where_two_overlap():
    assert glossary.match("The jump gate is shut.", TERMS) == [("jump gate", "cổng nhảy")]
    assert glossary.match("The jump gate and the gate.", TERMS) == [("jump gate", "cổng nhảy"), ("gate", "cổng")]


def test_missing_targets_ignore_case_and_spelling_of_tones():
    pairs = [("peace", "hoà bình"), ("ash", "tro")]
    assert glossary.missing("Hòa Bình muôn năm.", pairs) == ["tro"]


def test_a_glossary_file_skips_blank_lines_and_comments(tmp_path):
    path = tmp_path / "terms.txt"
    path.write_text("\ufeff# names\n\nWarden = Người Canh Ải\nHelion=Helion\n", encoding="utf-8")
    assert glossary.load(path) == [("Warden", "Người Canh Ải"), ("Helion", "Helion")]


@pytest.mark.parametrize("line", ["Warden", "= x", "a =", "a = b = c"])
def test_a_bad_glossary_line_is_named(tmp_path, line):
    path = tmp_path / "terms.txt"
    path.write_text(f"ok = được\n{line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        glossary.load(path)
