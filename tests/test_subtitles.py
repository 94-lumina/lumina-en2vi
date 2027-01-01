import pytest

from envi.subtitles import parse_srt, render_srt, split_text, translate_cues


def srt(*cues):
    """Cues as (start second, end second, text)."""
    blocks = [
        f"{n}\n00:00:{start:06.3f} --> 00:00:{end:06.3f}\n{text}".replace(".", ",", 2)
        for n, (start, end, text) in enumerate(cues, 1)
    ]
    return "\n\n".join(blocks) + "\n"


def run(source, replies=None, style="neutral"):
    """Translate with a fake model that upper-cases; returns the cue texts and what it was sent."""
    sent = []

    def model(texts, styles, previous):
        sent.extend(zip(texts, styles, [list(p) for p in previous]))
        return [(replies or {}).get(t, t.upper()) for t in texts]

    return [cue.text for cue in translate_cues(parse_srt(source), style, model)], sent


def test_parsing_and_writing_keeps_numbers_and_times():
    source = srt((1, 2, "Hello."), (3, 4.5, "Two\nlines."))
    assert render_srt(parse_srt(source)) == source


def test_windows_line_ends_and_a_bom_are_read():
    cues = parse_srt("\ufeff1\r\n00:00:01,000 --> 00:00:02,000\r\nHi.\r\n\r\n")
    assert [(c.start, c.end, c.text) for c in cues] == [(1000, 2000, "Hi.")]


def test_a_blank_line_inside_a_cue_does_not_lose_text():
    [cue] = parse_srt("1\n00:00:01,000 --> 00:00:02,000\nFirst\n\nsecond\n")
    assert cue.text == "First\nsecond"


def test_a_file_that_is_not_srt_is_refused():
    with pytest.raises(ValueError, match="line 1"):
        parse_srt("just some text\n")


def test_wrapped_lines_of_one_cue_are_one_sentence():
    texts, sent = run(srt((1, 2, "Open the\ndoor now.")))
    assert [s[0] for s in sent] == ["Open the door now."]
    assert texts == ["OPEN THE DOOR NOW."]


def test_a_sentence_over_two_cues_is_translated_once_and_split_back():
    texts, sent = run(srt((1, 2, "I will go there,"), (2.2, 3, "when the sun rises.")))
    assert [s[0] for s in sent] == ["I will go there, when the sun rises."]
    assert texts == ["I WILL GO THERE,", "WHEN THE SUN RISES."]


@pytest.mark.parametrize(
    "first, second",
    [
        ("It is done.", "and more"),
        ("Who is there?", "me"),
        ("Wait...", "Stop"),
        ("I was-", "no"),
        ("[DOOR SLAMS]", "hello"),
        ("Listen", "- What?"),
        ("Listen", "JOHN: no"),
    ],
)
def test_separate_sentences_and_speakers_are_not_joined(first, second):
    _, sent = run(srt((1, 2, first), (2, 3, second)))
    assert len(sent) == 2


def test_dots_continue_into_a_lower_case_cue():
    _, sent = run(srt((1, 2, "If only..."), (2, 3, "...we had known.")))
    assert len(sent) == 1


def test_a_long_pause_ends_the_sentence():
    _, sent = run(srt((1, 2, "And then"), (3.5, 4, "he left")))
    assert len(sent) == 2


def test_at_most_three_cues_are_joined():
    _, sent = run(srt(*[(n, n + 1, "and on") for n in range(1, 8)]))
    assert [s[0] for s in sent] == ["and on and on and on", "and on and on and on", "and on"]


def test_two_speakers_in_one_cue_stay_two_lines():
    texts, sent = run(srt((1, 2, "- Who are you?\n- A friend.")))
    assert [s[0] for s in sent] == ["Who are you?", "A friend."]
    assert texts == ["- WHO ARE YOU?\n- A FRIEND."]


def test_italics_of_each_cue_stay_with_that_cue():
    texts, sent = run(srt((1, 2, "<i>Long ago,</i>"), (2, 3, "<i>there was a king.</i>")))
    assert [s[0] for s in sent] == ["Long ago, there was a king."]
    assert texts == ["<i>LONG AGO,</i>", "<i>THERE WAS A KING.</i>"]


def test_music_notes_are_kept_around_the_words():
    texts, sent = run(srt((1, 2, "♪ Take me home ♪")))
    assert [s[0] for s in sent] == ["Take me home"]
    assert texts == ["♪ TAKE ME HOME ♪"]


def test_the_two_lines_before_are_the_context_until_a_long_pause():
    _, sent = run(srt((1, 2, "One."), (2, 3, "Two."), (3, 4, "Three."), (4, 5, "Four."), (30, 31, "Five.")))
    assert [s[2] for s in sent] == [[], ["One."], ["One.", "Two."], ["Two.", "Three."], []]


def test_the_style_is_used_for_every_line_and_empty_cues_are_left_alone():
    texts, sent = run(srt((1, 2, "Hi."), (3, 4, "")), style="casual")
    assert [s[1] for s in sent] == ["casual"]
    assert texts == ["HI.", ""]


def test_a_long_line_is_wrapped_into_two():
    reply = "Tôi đã định nói với bạn chuyện này từ lâu lắm rồi mà chưa có dịp."
    texts, _ = run(srt((1, 2, "Long.")), replies={"Long.": reply})
    assert texts[0].count("\n") == 1
    assert texts[0].replace("\n", " ") == reply
    assert max(len(line) for line in texts[0].split("\n")) <= 42


def test_splitting_prefers_punctuation_near_the_target():
    assert split_text("một hai ba, bốn năm sáu bảy", [1, 1]) == ["một hai ba,", "bốn năm sáu bảy"]


def test_splitting_never_breaks_a_tag_and_never_leaves_a_part_empty():
    assert split_text('<font color="red">a</font> b', [1, 5]) == ['<font color="red">a</font>', "b"]
    assert split_text("Ừ.", [1, 1]) == ["Ừ.", "Ừ."]
    assert all(split_text("a b c", [100, 1, 1]))


def test_line_ends_converted_twice_are_still_one_cue():
    [cue] = parse_srt("1\r\r\n00:00:01,000 --> 00:00:02,000\r\r\nHi.\r\r\n")
    assert cue.text == "Hi."


@pytest.mark.parametrize(
    "first, second",
    [("♪ Take me home ♪", "Press it"), ("Press it", "♪ Take me home ♪"), ("<i>Meanwhile</i>", "Sit down.")],
)
def test_lyrics_and_differently_styled_cues_are_not_joined(first, second):
    _, sent = run(srt((1, 2, first), (2, 3, second)))
    assert len(sent) == 2


def test_a_minus_sign_is_not_taken_for_a_speaker_dash():
    _, sent = run(srt((1, 2, "-5 degrees tonight.")))
    assert [s[0] for s in sent] == ["-5 degrees tonight."]


@pytest.mark.parametrize("text", ["...", "?!", "1990", "- ...\n- !"])
def test_a_cue_without_words_is_left_alone(text):
    texts, sent = run(srt((1, 2, text)))
    assert texts == [text] and sent == []
