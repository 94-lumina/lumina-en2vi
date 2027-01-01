import logging

from envi.markup import translate_keeping_tokens


def run(text, reply, style="neutral", previous=()):
    """Translate one line with a fake model; returns the output and what the model was sent."""
    sent = []

    def model(texts, styles, contexts):
        sent.extend(zip(texts, styles, [list(c) for c in contexts]))
        return [reply(t) for t in texts]

    [out] = translate_keeping_tokens([text], [style], [previous], model)
    return out, sent


def test_a_line_without_tokens_goes_to_the_model_as_it_is():
    out, sent = run("Open the door.", lambda t: "Mở cửa.", "casual", ["Hi."])
    assert out == "Mở cửa."
    assert sent == [("Open the door.", "casual", ["Hi."])]


def test_tokens_are_masked_and_put_back_where_the_model_moved_them():
    out, sent = run("You need {0} gold to buy {1}.", lambda t: "Để mua [2] bạn cần [1] vàng.")
    assert sent[0][0] == "You need [1] gold to buy [2]."
    assert out == "Để mua {1} bạn cần {0} vàng."


def test_tags_around_the_whole_line_are_not_sent():
    out, sent = run(r"{\an8}<i>Three years later</i>", lambda t: "Ba năm sau")
    assert sent[0][0] == "Three years later"
    assert out == r"{\an8}<i>Ba năm sau</i>"


def test_two_tagged_parts_are_not_taken_for_one_frame():
    out, sent = run("<i>No</i> means <i>no</i>", lambda t: "[1]Không[2] là [3]không[4]")
    assert sent[0][0] == "[1]No[2] means [3]no[4]"
    assert out == "<i>Không</i> là <i>không</i>"


def test_tags_stay_against_their_words_and_line_breaks_keep_their_spacing():
    out, _ = run(r"New <b>key</b> found!\nTake it.", lambda t: "Có [1] khóa [2] mới! [3] Lấy đi.")
    assert out == r"Có <b>khóa</b> mới!\nLấy đi."


def test_a_placeholder_at_the_end_stays_in_the_sentence():
    out, sent = run("Error code: {0}", lambda t: "Mã lỗi: [1]")
    assert sent[0][0] == "Error code: [1]"
    assert out == "Mã lỗi: {0}"


def test_a_line_with_nothing_to_translate_is_returned_unchanged():
    out, sent = run("<i>{0}</i> - %d", lambda t: "sai")
    assert out == "<i>{0}</i> - %d"
    assert sent == []


def test_a_lost_mask_translates_the_parts_around_the_tokens(caplog):
    replies = {"Give [1] to the king.": "Đưa cho vua.", "Give": "Đưa", "to the king.": "cho vua."}
    with caplog.at_level(logging.WARNING):
        out, sent = run("<i>Give {item} to the king.</i>", replies.__getitem__, "epic")
    assert out == "<i>Đưa {item} cho vua.</i>"
    assert [s[1] for s in sent] == ["epic", "epic", "epic"]
    assert "{item}" in caplog.text


def test_closing_tag_before_its_opening_tag_counts_as_broken():
    replies = {"A [1]red[2] key.": "Chìa [2]đỏ[1].", "A": "Một", "red": "đỏ", "key.": "chìa."}
    out, _ = run("A <b>red</b> key.", replies.__getitem__)
    assert out == "Một <b>đỏ</b> chìa."


def test_tokens_are_removed_from_the_context_lines():
    _, sent = run("Yes.", lambda t: "Vâng.", previous=["<i>Are you {name}?</i>"])
    assert sent[0][2] == ["Are you ?"]


def test_order_of_lines_is_kept_across_a_batch():
    def model(texts, styles, contexts):
        return [t.upper() for t in texts]

    out = translate_keeping_tokens(["a {0}", "{1}", "c"], ["neutral"] * 3, [(), (), ()], model)
    assert out == ["A {0}", "{1}", "C"]


def test_number_keys_are_not_confused_with_the_masks():
    out, sent = run("Press [2], then [1].", lambda t: "Nhấn [1], rồi [2].")
    assert sent[0][0] == "Press [1], then [2]."
    assert out == "Nhấn [2], rồi [1]."


def test_a_line_without_any_letter_never_reaches_the_model():
    lines = ["", "   ", "1990", "?!"]
    sent = []
    out = translate_keeping_tokens(lines, ["neutral"] * 4, [()] * 4, lambda t, s, p: sent.extend(t) or ["x"] * len(t))
    assert out == lines and sent == []
