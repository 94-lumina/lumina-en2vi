"""Tests for synthetic dialogue generation, using a fake model."""

import csv
import json
from pathlib import Path

import pytest

from envi.data import synth


def spec_for(style, seed=0):
    return synth.sample_spec(style, seed, doc_id="S001")


def test_sampling_is_repeatable_and_varied():
    assert spec_for("epic", 1) == spec_for("epic", 1)
    assert len({spec_for("epic", seed).setting for seed in range(30)}) > 3


def test_couple_scene_gives_each_speaker_their_own_style_and_forms():
    a, b = spec_for("couple").characters

    assert (a.gender, a.style, a.self_form, a.other_form) == ("male", "older_male", "anh", "em")
    assert (b.gender, b.style, b.self_form, b.other_form) == ("female", "younger_to_male", "em", "anh")


def test_couple_roles_describe_one_relationship():
    for seed in range(20):
        a, b = spec_for("couple", seed).characters
        assert (a.role, b.role) in {("boyfriend", "girlfriend"), ("husband", "wife")}


def test_formal_forms_follow_the_listener_gender():
    for seed in range(20):
        a, b = spec_for("formal", seed).characters
        expected = {"male": {"ông", "anh"}, "female": {"bà", "chị"}}
        assert a.other_form in expected[b.gender]
        assert b.other_form in expected[a.gender]


def test_every_style_group_can_be_sampled():
    for group in synth.STYLE_GROUPS:
        assert len(spec_for(group).characters) == 2


def test_prompts_carry_the_characters_and_forms():
    spec = spec_for("couple")
    script = synth.script_messages(spec)[0]["content"]
    translate = synth.translate_messages(spec, [{"speaker": "A", "en": "I love you."}])[0]["content"]

    assert spec.characters[0].name in script and spec.setting in script
    assert 'When A speaks: "I" = anh, "you" = em' in translate
    assert 'When B speaks: "I" = em, "you" = anh' in translate
    assert "I love you." in translate


def test_parse_list_ignores_text_around_the_json():
    assert synth.parse_list('Sure!\n```json\n[{"vi": "a [E] b"}]\n```') == [{"vi": "a [E] b"}]
    assert synth.parse_list("no json here") is None
    assert synth.parse_list('[{"vi": ') is None
    assert synth.parse_list('["just text"]') is None


@pytest.mark.parametrize(
    "en, vi, style, issue",
    [
        ("Press [E].", "Nhấn đi.", "neutral", "tokens"),
        ("You did it.", "Ông/bà làm được rồi.", "formal", "two-options"),
        ("Go.", "走 đi.", "neutral", "foreign-script"),
        ("You did it.", "Bạn làm được rồi.", "epic", "wrong-pronoun"),
        ("I was thinking that...", "Ta đang nghĩ vậy.", "epic", "cut-off"),
        ("I am tired.", "Em mệt rồi.", "older_male", "swapped-roles"),
        ("I am tired.", "Mày mệt rồi.", "rough", "swapped-roles"),
        ("Hello.", "  ", "neutral", "empty"),
    ],
)
def test_check_line_finds_problems(en, vi, style, issue):
    assert issue in synth.check_line(en, vi, style)


@pytest.mark.parametrize(
    "en, vi, style",
    [
        ("I am tired.", "Anh mệt rồi.", "older_male"),
        ("We were never friends.", "Ta và ngươi chưa bao giờ là bạn bè.", "epic"),
        ("That boy is mine.", "Cậu bé đó là của ta.", "epic"),
        ("He and/or she.", "Anh ấy và cô ấy.", "neutral"),
    ],
)
def test_check_line_accepts_good_lines(en, vi, style):
    assert synth.check_line(en, vi, style) == []


def fake_chat(script, translation):
    answers = iter([json.dumps(script), json.dumps(translation, ensure_ascii=False)])
    return lambda messages, sample: next(answers)


def test_generate_scene_builds_records_with_flags():
    spec = spec_for("couple")
    script = [{"speaker": "A", "en": "I am here."}, {"speaker": "B", "en": "I was so worried."}]
    translation = [{"speaker": "A", "vi": "Anh đây."}, {"speaker": "B", "vi": "Anh lo lắm."}]

    records = synth.generate_scene(spec, fake_chat(script, translation), source="teacher")

    assert [(r["pos"], r["style"], r["source"], r["tier"]) for r in records] == [
        (1, "older_male", "teacher", "public"),
        (2, "younger_to_male", "teacher", "public"),
    ]
    assert records[0]["flags"] == [] and records[1]["flags"] == ["swapped-roles"]


@pytest.mark.parametrize(
    "script, translation",
    [
        ("not a list", []),
        ([{"speaker": "C", "en": "Hi."}], [{"speaker": "C", "vi": "Chào."}]),
        ([{"speaker": "A", "en": "Hi."}], []),
        ([{"speaker": "A", "en": "Hi."}], [{"speaker": "B", "vi": "Chào."}]),
    ],
)
def test_generate_scene_rejects_malformed_answers(script, translation):
    assert synth.generate_scene(spec_for("neutral"), fake_chat(script, translation), source="t") is None


def test_scenes_never_ask_for_placeholders():
    assert not any("placeholder" in (spec_for("epic", seed).extras or "") for seed in range(60))



def test_epic_scenes_cover_ranked_relationships():
    pairs = {tuple((c.self_form, c.other_form) for c in spec_for("epic", s).characters) for s in range(200)}

    assert (("ta", "ngươi"), ("ta", "ngươi")) in pairs
    assert (("ta", "ngươi"), ("thần", "bệ hạ")) in pairs
    assert (("ta", "ngươi"), ("thuộc hạ", "ngài")) in pairs
    assert (("ta", "con"), ("con", "sư phụ")) in pairs
    assert (("ta", "ngươi"), ("tôi", "ngài")) in pairs


def test_equal_forms_come_with_characters_of_similar_age():
    for group in ("neutral", "casual", "formal", "rough"):
        assert "similar age, not related" in synth.script_messages(spec_for(group))[0]["content"]


def test_rough_scenes_are_not_always_hostile():
    assert len({spec_for("rough", seed).relation for seed in range(40)}) == 2


def test_length_and_ending_vary_and_the_last_line_is_not_then():
    specs = [spec_for("epic", seed) for seed in range(60)]

    assert {spec.lines for spec in specs} == set(range(8, 15))
    assert len({spec.ending for spec in specs}) >= 5
    prompt = synth.script_messages(specs[0])[0]["content"]
    assert specs[0].ending in prompt and 'Do not start the last line with "Then"' in prompt


def test_invented_game_terms_stay_out_of_everyday_scenes():
    for group in ("casual", "formal", "rough", "couple"):
        assert not any("game terms" in (spec_for(group, seed).extras or "") for seed in range(80))


@pytest.mark.parametrize(
    "en, vi, style",
    [
        ("Run.", "Chạy đi ạ.", "epic"),
        ("It is a contract.", "Đó là hợp đồng.", "epic"),
        ("He was taken by the sea.", "Hắn bị cuốn đi bởi biển.", "neutral"),
    ],
)
def test_check_line_flags_register_and_calques(en, vi, style):
    assert synth.check_line(en, vi, style)


def test_swapped_roles_uses_the_speaker_own_forms():
    courtier = ("thần", "bệ hạ")

    assert synth.check_line("I am ready.", "Bệ hạ đã sẵn sàng.", "epic", courtier) == ["swapped-roles"]
    assert synth.check_line("I am ready.", "Thần đã sẵn sàng.", "epic", courtier) == []


def test_translation_prompt_asks_for_meaning_and_referents():
    prompt = synth.translate_messages(spec_for("epic"), [{"speaker": "A", "en": "Go."}])[0]["content"]

    for rule in ("Read the whole scene first", "idioms", "wordplay", "fit the line before it"):
        assert rule in prompt


def test_script_prompt_asks_for_plain_english():
    assert "plain everyday wording" in synth.script_messages(spec_for("rough"))[0]["content"]


def test_translation_prompt_shows_examples_for_its_style():
    for group in synth.STYLE_GROUPS:
        prompt = synth.translate_messages(spec_for(group), [{"speaker": "A", "en": "Go."}])[0]["content"]
        for en, vi in synth.STYLE_EXAMPLES[group]:
            assert f"{en} => {vi}" in prompt
        assert len(synth.STYLE_EXAMPLES[group]) >= 2


def test_examples_never_come_from_the_test_sets():
    used = {en.lower() for pairs in synth.STYLE_EXAMPLES.values() for en, _ in pairs}
    for path in Path("testsets").glob("*.csv"):
        with path.open(encoding="utf-8-sig", newline="") as handle:
            assert not used & {row["english"].lower() for row in csv.DictReader(handle)}


def test_epic_rules_cover_inclusive_we_and_repeated_cho():
    prompt = synth.translate_messages(spec_for("epic"), [{"speaker": "A", "en": "Go."}])[0]["content"]

    assert '"we" is "chúng ta"' in prompt and "chớ sparingly" in prompt


def test_scenes_vary_enough_to_be_generated_in_bulk():
    for group in synth.STYLE_GROUPS:
        specs = [spec_for(group, seed) for seed in range(2000)]
        assert len({s.setting for s in specs}) >= 16
        assert len({s.situation for s in specs}) >= 14
        # About 20,000 combinations: 2,000 random draws repeat some by chance.
        assert len({(s.setting, s.situation, s.mood, s.ending) for s in specs}) > 1850
    assert specs[0].situation in synth.script_messages(specs[0])[0]["content"]
