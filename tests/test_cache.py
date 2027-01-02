import json
import os

import pytest

from envi import inputs
from envi.train import cache, data


def write(folder, records):
    (folder / "train.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8"
    )


def record(en, vi, style="neutral", prev=(), tier="public"):
    return {"en": en, "vi": vi, "style": style, "source": "s", "tier": tier, "prev": list(prev)}


@pytest.fixture
def folder(tmp_path, toy_pairs):
    records = [record(en, vi, "epic", ["We.", "You."][: i % 3]) for i, (en, vi) in enumerate(toy_pairs)]
    write(tmp_path, records)
    return tmp_path


def plain(example):
    return (example.style, [list(map(int, p)) for p in example.previous],
            list(map(int, example.current)), list(map(int, example.target)))


def test_cached_examples_equal_the_ones_loaded_directly(folder, sp, sp_path, monkeypatch):
    monkeypatch.setattr(cache, "CHUNK", 7)
    cached = cache.open_dataset(folder, sp_path, "public")
    direct = data.load(folder / "train.jsonl", sp, "public")
    assert len(cached) == len(direct) == 100
    assert [plain(cached[i]) for i in range(100)] == [plain(direct[i]) for i in range(100)]
    assert data.plan(cached, sp, 0, 1, 300)[0] == data.plan(direct, sp, 0, 1, 300)[0]


def test_the_cache_is_made_once_and_again_when_the_data_changes(folder, sp_path):
    cache.open_dataset(folder, sp_path, "public")
    tokens = next(folder.glob("tokens-*/tokens.bin"))
    os.utime(tokens, ns=(0, 0))
    cache.open_dataset(folder, sp_path, "public")
    assert tokens.stat().st_mtime_ns == 0

    write(folder, [record("Run!", "Chạy đi!")])
    assert len(cache.open_dataset(folder, sp_path, "public")) == 1


def test_a_cache_cut_off_while_writing_is_made_again(folder, sp_path):
    cache.open_dataset(folder, sp_path, "public")
    next(folder.glob("tokens-*/meta.json")).unlink()
    next(folder.glob("tokens-*/tokens.bin")).write_bytes(b"")
    assert len(cache.open_dataset(folder, sp_path, "public")) == 100


def test_a_public_cache_refuses_personal_records(tmp_path, sp_path):
    write(tmp_path, [record("Run!", "Chạy đi!", tier="personal")])
    for _ in range(2):
        with pytest.raises(ValueError, match="personal"):
            cache.open_dataset(tmp_path, sp_path, "public")
    assert len(cache.open_dataset(tmp_path, sp_path, "personal")) == 1
    with pytest.raises(ValueError, match="personal"):
        cache.open_dataset(tmp_path, sp_path, "public")


def test_term_hints_are_cached_and_kept_when_the_context_is_dropped(tmp_path, sp, sp_path):
    hinted = record("I see the gate.", "Tôi thấy cái cổng.", "epic", ["We."])
    hinted["terms"] = [["gate", "cổng"]]
    write(tmp_path, [hinted, record("Run!", "Chạy đi!")])
    cached = cache.open_dataset(tmp_path, sp_path, "public")
    for keep, prev in ((True, ["We."]), (False, [])):
        source, _, _ = data.collate(cached, sp, [(0, keep)], pad=400)
        assert source[0].tolist() == inputs.encode_source(sp, hinted["en"], "epic", prev, glossary=hinted["terms"])
    assert data.collate(cached, sp, [(1, True)], pad=400)[0][0].tolist() == inputs.encode_source(sp, "Run!")
