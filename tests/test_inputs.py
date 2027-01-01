import pytest

from envi import inputs


def ids(sp, text):
    return sp.encode(text)


def test_source_holds_tag_context_line_and_end(sp):
    sep = sp.piece_to_id("<sep>")
    got = inputs.encode_source(sp, "I see the gate.", "epic", ["We want a sword.", "You find the king."])
    assert got == [
        sp.piece_to_id("<epic>"), *ids(sp, "We want a sword."), sep, *ids(sp, "You find the king."), sep,
        *ids(sp, "I see the gate."), sp.eos_id(),
    ]


def test_source_without_context(sp):
    assert inputs.encode_source(sp, "Run!") == [sp.piece_to_id("<neutral>"), *ids(sp, "Run!"), sp.eos_id()]


def test_only_the_last_two_lines_of_context_count(sp):
    got = inputs.encode_source(sp, "Run!", previous=["I see the gate.", "We.", "You."])
    assert got == inputs.encode_source(sp, "Run!", previous=["We.", "You."])


def test_text_is_normalized(sp):
    assert inputs.encode_source(sp, "Hoà…") == inputs.encode_source(sp, "Hòa...")


def test_oldest_context_is_dropped_first(sp):
    short = inputs.encode_source(sp, "I see the gate.", previous=["You find the king."])
    got = inputs.encode_source(sp, "I see the gate.", previous=["We want a sword. " * 40, "You find the king."], limit=len(short))
    assert got == short


def test_a_line_too_long_is_cut_and_still_ends(sp):
    got = inputs.encode_source(sp, "I see the gate. " * 100, limit=20)
    assert len(got) == 20
    assert got[0] == sp.piece_to_id("<neutral>") and got[-1] == sp.eos_id()


def test_target_ends_and_is_limited(sp):
    assert inputs.encode_target(sp, "Chạy.") == [*ids(sp, "Chạy."), sp.eos_id()]
    long = inputs.encode_target(sp, "Tôi thấy. " * 100, limit=10)
    assert len(long) == 10 and long[-1] == sp.eos_id()


def test_unknown_style_is_an_error(sp):
    with pytest.raises(ValueError):
        inputs.encode_source(sp, "Run!", "pirate")
