"""The training set of the dialogue and style stage."""

import json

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
