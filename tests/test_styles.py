"""The training set of the dialogue and style stage."""

import json
import random

from envi.data import styles


def record(doc_id, pos, en, vi, style="neutral", source="web"):
    return {"doc_id": doc_id, "pos": pos, "en": en, "vi": vi, "style": style, "tier": "public",
            "source": source, "flags": []}


def write(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    return path


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def base_dataset(tmp_path, web_lines=200):
    """A built dataset of the base stage: web lines, and a synthetic one among them."""
    web = [
        {**record(f"w{i}", 0, f"Web {i}.", f"Mạng {i}.", "formal" if i % 2 else "neutral", "finetranslations"),
         "prev": ["Before."]}
        for i in range(web_lines)
    ]
    web.append({**record("s", 0, "Synthetic in base.", "Câu tổng hợp.", "epic", "deepseek-flash"), "prev": []})
    write(tmp_path / "base" / "train.jsonl", web)
    write(tmp_path / "base" / "valid.jsonl", [
        {**record("v", 0, "Held web.", "Giữ lại.", "formal", "finetranslations"), "prev": []},
        {**record("d", 0, "Held synthetic.", "Giữ.", "epic", "deepseek-flash"), "prev": []},
    ])
    (tmp_path / "base" / "stats.json").write_text(
        json.dumps({"train_source": {"finetranslations": web_lines, "deepseek-flash": 1}}), encoding="utf-8"
    )
    return tmp_path / "base"


def synthetic(tmp_path, name, scenes):
    return [write(tmp_path / f"{name}.jsonl", [
        record(f"{name}-{s}", pos, f"{name} {s} {pos}.", f"Câu {name} {s} {pos}.", "rough", name)
        for s in range(scenes) for pos in (1, 2)
    ])]


def build(tmp_path, **options):
    corpora = [synthetic(tmp_path, "one", 10), synthetic(tmp_path, "two", 10)]
    settings = {"exclude": set(), "repeat": 3, "web_ratio": 1.0, "valid_pairs": 4, **options}
    stats = styles.build_styles(corpora, base_dataset(tmp_path), tmp_path / "out", "public", **settings)
    return read(tmp_path / "out" / "train.jsonl"), read(tmp_path / "out" / "valid.jsonl"), stats


def test_synthetic_lines_are_repeated_and_joined_by_web_lines(tmp_path):
    train, _, stats = build(tmp_path)
    mine = [r for r in train if r["source"] in ("one", "two")]
    web = [r for r in train if r["source"] == "finetranslations"]
    # Two corpora of 20 lines, 4 of each held out, three copies.
    assert len(mine) == 96 and len({r["en"] for r in mine}) == 32
    assert 60 < len(web) < 130 and len(web) + len(mine) == len(train)
    assert stats["train"] == len(train) and stats["train_source"]["finetranslations"] == len(web)
    assert mine[-1]["prev"] or mine[-2]["prev"]


def test_web_lines_keep_their_context_and_are_read_as_neutral(tmp_path):
    train, valid, _ = build(tmp_path)
    web = [r for r in train + valid if r["source"] == "finetranslations"]
    assert {r["style"] for r in web} == {"neutral"}
    assert all(r["prev"] == ["Before."] for r in web if r in train)
    assert {r["style"] for r in train if r["source"] == "one"} == {"rough"}


def test_validation_holds_unseen_scenes_and_the_base_web_lines(tmp_path):
    train, valid, stats = build(tmp_path)
    assert sorted({r["source"] for r in valid}) == ["finetranslations", "one", "two"]
    assert not {r["doc_id"] for r in valid} & {r["doc_id"] for r in train}
    assert "Held synthetic." not in {r["en"] for r in valid}
    assert stats["valid"] == len(valid) == 9


def test_augmented_lines_change_the_english_and_not_the_meaning():
    line = {"en": "Take the Old Road.", "vi": "Đi Đường Cũ.", "prev": ["Wait Here."]}
    rng = random.Random(1)
    seen = {(r["en"], r["vi"], tuple(r["prev"])) for r in (styles.augment(line, rng) for _ in range(60))}
    assert seen == {
        ("take the old road.", "Đi Đường Cũ.", ("wait here.",)),
        ("Take the Old Road", "Đi Đường Cũ", ("Wait Here.",)),
    }
    assert line["en"] == "Take the Old Road." and line["prev"] == ["Wait Here."]


def test_short_lines_are_also_seen_capitalised_like_names():
    line = {"en": "iron sword", "vi": "kiếm sắt", "prev": []}
    rng = random.Random(1)
    assert {styles.augment(line, rng)["en"] for _ in range(20)} == {"Iron Sword"}


def test_a_line_with_nothing_to_vary_is_kept():
    line = {"en": "why?", "vi": "sao?", "prev": []}
    assert styles.augment({**line, "en": "42?"}, random.Random(1))["en"] == "42?"


def test_augmentation_keeps_the_size_and_leaves_validation_alone(tmp_path):
    train, valid, stats = build(tmp_path, augment_share=1.0)
    mine = [r for r in train if r["source"] in ("one", "two")]
    assert len(mine) == 96 and stats["augment"] == 1.0
    assert any(r["en"] == r["en"].lower() for r in mine) and any(not r["en"].endswith(".") for r in mine)
    assert all(r["en"].endswith(".") for r in valid)


def test_translated_lines_are_all_trained_on_and_none_held_out(tmp_path):
    extra = write(tmp_path / "translated.jsonl", [
        record(f"E{i}", 0, f"Listed {i}.", f"Liệt kê {i}.", "neutral", "tatoeba") for i in range(6)
    ])
    train, valid, stats = build(tmp_path, extra=[extra])
    assert stats["train_source"]["tatoeba"] == 18
    assert not [r for r in valid if r["source"] == "tatoeba"]


def test_a_share_of_lines_carries_term_hints(tmp_path):
    names = write(tmp_path / "named.jsonl", [
        record(f"n{i}", 0, f"I asked Victor {i}.", f"Tôi đã hỏi Victor {i}.", "rough", "named") for i in range(40)
    ])
    words = write(tmp_path / "words.jsonl", [record("w", 0, "Sword", "Thanh kiếm", source="words")])
    styles.build_styles(
        [[names]], base_dataset(tmp_path), tmp_path / "out", "public", set(), repeat=2, valid_pairs=2,
        extra=[words], hint_share=0.25,
    )
    train = read(tmp_path / "out" / "train.jsonl")
    hinted = [r for r in train if "terms" in r]
    assert 0.1 < len(hinted) / len(train) < 0.4
    assert all(en in r["en"] and vi.lower() in r["vi"].lower() for r in hinted for en, vi in r["terms"])
    assert read(tmp_path / "out" / "valid.jsonl") and not any("terms" in r for r in read(tmp_path / "out" / "valid.jsonl"))
    stats = json.loads((tmp_path / "out" / "stats.json").read_text(encoding="utf-8"))
    assert stats["hinted"] == len(hinted)
