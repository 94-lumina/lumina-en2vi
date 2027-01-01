import json

import pytest

from envi.data import build as build_module
from envi.data.build import build
from envi.data.normalize import match_key


def record(doc_id, pos, en, vi, style="neutral", tier="public", source="web", flags=None):
    row = {"doc_id": doc_id, "pos": pos, "en": en, "vi": vi, "style": style, "tier": tier, "source": source}
    if flags is not None:
        row["flags"] = flags
    return row


def write(path, records):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    return path


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def run(tmp_path, *corpora, tier="public", exclude=frozenset(), valid_pairs=0):
    paths = [[write(tmp_path / f"{i}.jsonl", records)] for i, records in enumerate(corpora)]
    stats = build(paths, tmp_path / "out", tier, set(exclude), valid_pairs)
    return read(tmp_path / "out" / "train.jsonl"), read(tmp_path / "out" / "valid.jsonl"), stats


def test_public_build_leaves_personal_records_out(tmp_path):
    records = [record("a", 0, "One.", "Một."), record("b", 0, "Two.", "Hai.", tier="personal")]
    train, _, stats = run(tmp_path, records)
    assert [r["en"] for r in train] == ["One."]
    assert stats["dropped"] == {"personal-tier": 1}


def test_personal_build_keeps_both_tiers(tmp_path):
    records = [record("a", 0, "One.", "Một."), record("b", 0, "Two.", "Hai.", tier="personal")]
    train, _, _ = run(tmp_path, records, tier="personal")
    assert [r["en"] for r in train] == ["One.", "Two."]


def test_test_set_lines_are_removed_from_pairs_and_context(tmp_path):
    records = [record("a", 1, "Hello there.", "Chào."), record("a", 2, "Run!", "Chạy đi!")]
    train, _, stats = run(tmp_path, records, exclude={match_key("Hello there.")})
    assert [(r["en"], r["prev"]) for r in train] == [("Run!", [])]
    assert stats["dropped"] == {"test-set": 1}


def test_flagged_lines_are_dropped_but_still_serve_as_context(tmp_path):
    records = [record("a", 1, "Wait.", "Wait.", flags=["foreign"]), record("a", 2, "Go.", "Đi.", flags=[])]
    train, _, stats = run(tmp_path, records)
    assert [(r["en"], r["prev"]) for r in train] == [("Go.", ["Wait."])]
    assert stats["dropped"] == {"flagged": 1}


def test_context_is_at_most_two_nearby_lines_of_the_same_document(tmp_path):
    records = [
        record("a", 0, "A.", "a"), record("a", 1, "B.", "b"), record("a", 2, "C.", "c"),
        record("a", 3, "D.", "d"), record("a", 9, "E.", "e"), record("b", 10, "F.", "f"),
    ]
    train, _, _ = run(tmp_path, records)
    assert [r["prev"] for r in train] == [[], ["A."], ["A.", "B."], ["B.", "C."], [], []]


def test_duplicates_are_dropped_once_per_style(tmp_path):
    synthetic = [record("s", 1, "Yes.", "Ừ.", style="casual"), record("t", 1, "Yes.", "Ừ.", style="rough")]
    web = [record("w", 0, "Yes.", "Ừ.", style="casual"), record("x", 0, "yes.", "ừ.", style="casual")]
    train, _, stats = run(tmp_path, synthetic, web)
    assert [r["doc_id"] for r in train] == ["s", "t"]
    assert stats["dropped"] == {"duplicate": 2}


def test_validation_holds_whole_documents_of_each_corpus(tmp_path):
    first = [record(f"s{d}", p, f"s {d} {p}.", f"v {d} {p}") for d in range(10) for p in range(3)]
    second = [record(f"w{d}", p, f"w {d} {p}.", f"x {d} {p}") for d in range(10) for p in range(3)]
    train, valid, _ = run(tmp_path, first, second, valid_pairs=4)
    valid_docs = {r["doc_id"] for r in valid}
    assert len(valid) == 12  # two documents from each corpus reach four pairs
    assert sum(d.startswith("s") for d in valid_docs) == 2
    assert not valid_docs & {r["doc_id"] for r in train}
    assert len(train) == 48


def test_validation_pairs_never_appear_in_training(tmp_path):
    records = [record(f"d{d}", 0, "Same.", "Như nhau.") for d in range(5)]
    train, valid, _ = run(tmp_path, records, valid_pairs=1)
    assert len(valid) == 1 and train == []


def test_text_is_normalized(tmp_path):
    train, _, _ = run(tmp_path, [record("a", 0, "Peace.", "Hoà bình…")])
    assert train[0]["vi"] == "Hòa bình..."


def corpora_files(tmp_path):
    web = [
        [record(f"a{d}", p, f"a {d} {p}.", f"x {d} {p}") for d in range(6) for p in range(3)],
        [record(f"b{d}", p, f"b {d} {p}.", f"y {d} {p}") for d in range(6) for p in range(3)],
    ]
    return [[write(tmp_path / f"{i}.jsonl", records) for i, records in enumerate(web)]]


def outputs(folder):
    return [(folder / name).read_text(encoding="utf-8") for name in ("train.jsonl", "valid.jsonl", "stats.json")]


def test_several_workers_write_the_same_dataset_as_one(tmp_path):
    paths = corpora_files(tmp_path)
    build(paths, tmp_path / "one", "public", set(), 4)
    build(paths, tmp_path / "two", "public", set(), 4, workers=2)
    assert outputs(tmp_path / "one") == outputs(tmp_path / "two")


def interrupt(*args):
    raise KeyboardInterrupt


def test_an_interrupted_build_does_not_read_finished_files_again(tmp_path, monkeypatch):
    paths = corpora_files(tmp_path)
    build(paths, tmp_path / "whole", "public", set(), 4)
    with monkeypatch.context() as patch:
        patch.setattr(build_module, "_merge", interrupt)
        with pytest.raises(KeyboardInterrupt):
            build(paths, tmp_path / "out", "public", set(), 4)
    monkeypatch.setattr(build_module, "_records", interrupt)
    build(paths, tmp_path / "out", "public", set(), 4)
    assert outputs(tmp_path / "out") == outputs(tmp_path / "whole")
    assert not (tmp_path / "out" / "parts").exists()


def test_a_changed_corpus_file_is_read_again(tmp_path, monkeypatch):
    paths = corpora_files(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(build_module, "_merge", interrupt)
        with pytest.raises(KeyboardInterrupt):
            build(paths, tmp_path / "out", "public", set(), 0)
    write(paths[0][0], [record("new", 0, "New.", "Mới.")])
    stats = build(paths, tmp_path / "out", "public", set(), 0)
    assert stats["train"] == 19
