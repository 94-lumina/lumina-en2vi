"""Training lines with term hints, made from lines already there."""

import random

from envi.data import hints


def record(en, vi, prev=()):
    return {"en": en, "vi": vi, "prev": list(prev), "style": "neutral"}


def pool(words=(), names=(), excluded=()):
    lines = [record(en, vi) for en, vi in words]
    lines += [record(f"We saw {name} there.", f"Chúng tôi thấy {name} ở đó.") for name in names]
    return hints.Pool.build(lines[: len(words)], lines, excluded)


def test_the_pool_takes_short_terms_and_the_names_kept_in_both_languages():
    made = pool(
        [("Sword.", "Thanh kiếm."), ("Jump gate", "Cổng nhảy"), ("the gate", "cái cổng"), ("He is here", "Hắn đây"),
         ("He's merciless", "Hắn tàn nhẫn")],
        ["Victor"],
    )
    assert made.words == [("Sword", "Thanh kiếm"), ("Jump gate", "Cổng nhảy")]
    assert made.names == ["Victor"]


def test_held_terms_stay_out_of_the_pool_and_the_slots():
    made = pool([("warlock", "thuật sĩ"), ("ember blade", "kiếm tàn lửa"), ("sword", "thanh kiếm")],
                ["Helion", "Victor"], excluded={"warlock", "tàn lửa", "helion"})
    assert made.words == [("sword", "thanh kiếm")] and made.names == ["Victor"]
    assert hints.slots(record("Go to Helion now.", "Đến Helion ngay."), made) == []


def test_slots_are_names_and_known_pairs_present_on_both_sides():
    made = pool([("sword", "thanh kiếm"), ("king", "nhà vua")], ["Victor"])
    got = hints.slots(record("Give Victor the sword, not to the king.", "Đưa Victor thanh kiếm, đừng đưa vua."), made)
    assert sorted(got) == [("Victor", "Victor", True), ("sword", "thanh kiếm", False)]


def test_a_swapped_term_replaces_both_sides_and_the_context():
    made = pool([("sword", "thanh kiếm"), ("warden", "người canh ải")])
    line = record("The sword is mine.", "Thanh kiếm là của tôi.", prev=["Is that a sword?"])
    got = hints.add(line, made, random.Random(0), swap=1.0)
    assert got["en"] == "The warden is mine." and got["vi"] == "Người canh ải là của tôi."
    assert got["prev"] == ["Is that a warden?"] and got["terms"] == [["warden", "người canh ải"]]
    assert line["en"] == "The sword is mine."


def test_a_kept_term_is_only_hinted():
    made = pool([("sword", "thanh kiếm")], ["Victor"])
    line = record("Ask Victor.", "Hỏi Victor đi.")
    assert hints.add(line, made, random.Random(0), swap=0.0) == {**line, "terms": [["Victor", "Victor"]]}


def test_a_line_without_a_slot_is_not_hinted():
    assert hints.add(record("Run!", "Chạy đi!"), pool([("sword", "thanh kiếm")]), random.Random(0)) is None


def test_held_terms_come_from_the_glossary_set_and_the_unseen_probe_words(tmp_path):
    (tmp_path / "glossary.csv").write_text(
        "id,glossary,style,english,vietnamese,reviewed\nG1,Ember=Tàn Lửa; Grace=Ân Điển,epic,a,b,x\n",
        encoding="utf-8")
    (tmp_path / "probe.csv").write_text(
        "id,group,style,term,held_out,english,vietnamese,reviewed\n"
        "P1,word,neutral,warlock,yes,a,b,\nP2,word,neutral,demigod,no,a,b,\n", encoding="utf-8")
    assert hints.held_terms(tmp_path) == {"ember", "tàn lửa", "grace", "ân điển", "warlock"}


def test_adjectives_stay_out_of_the_pool():
    made = pool([("Wingless", "Không cánh"), ("Freeborn", "Sinh ra tự do"), ("Merciful", "Nhân từ"),
                 ("Sword", "Thanh kiếm")])
    assert made.words == [("Sword", "Thanh kiếm")]


def test_a_name_is_only_put_where_a_name_stood():
    made = pool([("sword", "thanh kiếm"), ("crown", "vương miện")], ["Victor"])
    rng = random.Random(0)
    for _ in range(100):
        got = hints.add(record("The sword is mine.", "Thanh kiếm là của tôi."), made, rng, swap=1.0)
        assert "victor" not in got["en"].lower()


def test_two_words_make_a_new_term_with_the_head_first_in_vietnamese():
    made = pool([("dragon", "rồng"), ("crown", "vương miện")])
    rng = random.Random(0)
    drawn = {made.draw(rng, named=False) for _ in range(200)}
    assert ("dragon crown", "vương miện rồng") in drawn and ("crown dragon", "rồng vương miện") in drawn
    assert ("dragon", "rồng") in drawn


def test_two_words_never_make_a_held_term():
    made = pool([("jump", "nhảy"), ("gate", "cổng")], excluded={"jump gate"})
    rng = random.Random(0)
    assert "jump gate" not in {made.draw(rng, named=False)[0] for _ in range(200)}


def test_every_hinted_term_is_still_in_the_line():
    made = pool([("sword", "kiếm"), ("shield", "khiên"), ("iron sword", "kiếm sắt")])
    rng = random.Random(0)
    for _ in range(300):
        got = hints.add(record("A sword and a shield.", "Một kiếm và một khiên."), made, rng)
        for en, vi in got["terms"]:
            assert en.lower() in got["en"].lower() and vi.lower() in got["vi"].lower(), got
