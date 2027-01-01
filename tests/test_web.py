"""Tests for turning web documents into training pairs, with a lookup table as the aligner."""

import json

import torch

from envi.data import web

MEANINGS = [
    ("The museum opens at nine.", "Bảo tàng mở cửa lúc chín giờ."),
    ("Tickets are sold at the door.", "Vé được bán tại cửa hoà nhạc."),
    ("Thank you for your visit.", "Cảm ơn quý khách đã ghé thăm."),
    ("See the website www.example.com now.", "Xem trang www.example.com ngay."),
]


def embed(texts):
    """Each known sentence has its own direction; its translation shares it."""
    vectors = torch.zeros(len(texts), len(MEANINGS) + 1)
    for row, text in enumerate(texts):
        for index, (en, vi) in enumerate(MEANINGS):
            if text in (en, web.normalize(vi)):
                vectors[row, index] = 1
        if not vectors[row].any():
            vectors[row, -1] = 1
    return vectors


def document(indexes, url="https://site.example/page"):
    return {
        "url": url,
        "translated_chunks": [" ".join(MEANINGS[i][0] for i in indexes)],
        "og_chunks": [" ".join(MEANINGS[i][1] for i in indexes)],
    }


def test_records_carry_position_style_source_and_tier():
    records, stats = web.process([document([0, 1, 2])], embed, name="f0", exclude=set())

    assert [(r["doc_id"], r["pos"], r["style"], r["source"], r["tier"]) for r in records] == [
        ("f0-0", 0, "neutral", "finetranslations", "public"),
        ("f0-0", 1, "neutral", "finetranslations", "public"),
        ("f0-0", 2, "formal", "finetranslations", "public"),
    ]
    assert records[1]["vi"] == "Vé được bán tại cửa hòa nhạc."
    assert (stats["documents"], stats["pairs"]) == (1, 3)


def test_bad_duplicate_and_test_set_lines_are_left_out_and_counted():
    rows = [document([0, 3]), document([0, 1])]

    records, stats = web.process(rows, embed, name="f0", exclude={web.match_key(MEANINGS[1][0])})

    assert [r["en"] for r in records] == [MEANINGS[0][0]]
    assert stats["rejected"] == {"junk": 1, "duplicate": 1, "test-set": 1}


def test_story_documents_go_to_the_personal_tier():
    records, _ = web.process([document([0], url="https://site.example/truyen/1")], embed, name="f0", exclude=set())

    assert records[0]["tier"] == "personal"


def test_batches_of_one_file_share_numbering_domains_and_duplicates():
    seen = set()
    first, _ = web.process([document([0])], embed, "f0", set(), seen=seen, stories={"site.example"})
    second, stats = web.process([document([0, 1])], embed, "f0", set(), first=1, seen=seen, stories=set())

    assert [(r["doc_id"], r["tier"]) for r in first + second] == [("f0-0", "personal"), ("f0-1", "public")]
    assert stats["rejected"] == {"duplicate": 1}


def test_documents_with_missing_or_uneven_chunks_are_skipped():
    rows = [{"url": "u", "og_chunks": ["a"], "translated_chunks": []}, {"url": "u", "og_chunks": None,
            "translated_chunks": None}]

    records, stats = web.process(rows, embed, name="f0", exclude=set())

    assert records == [] and stats["skipped"] == 2


def test_an_interrupted_file_resumes_after_its_last_whole_batch(tmp_path):
    path = tmp_path / "f0.tmp"
    records, _ = web.process([document([0]), document([1]), document([2])], embed, "f0", set())
    lines = [json.dumps(r, ensure_ascii=False) + "\n" for r in records]
    path.write_text("".join(lines) + '{"doc_id": "f0-3', encoding="utf-8")

    done, seen, pairs, tiers, styles = web.resume(path, batch=2)

    assert done == 2 and pairs == 2 and tiers == {"public": 2} and styles == {"neutral": 2}
    assert path.read_text(encoding="utf-8") == "".join(lines[:2])
    # The remaining documents are processed with the duplicates of the kept part still known.
    _, stats = web.process([document([0])], embed, "f0", set(), first=2, seen=seen, stories=set())
    assert stats["rejected"] == {"duplicate": 1}


def test_nothing_to_resume(tmp_path):
    assert web.resume(tmp_path / "missing.tmp", batch=2)[0] == 0


def test_story_domains_found_in_one_file_apply_to_the_others(tmp_path):
    assert web.shared_story_domains(tmp_path, "000_00000", {"a.example"}) == {"a.example"}
    assert web.shared_story_domains(tmp_path, "000_00001", {"b.example"}) == {"a.example", "b.example"}
    assert web.shared_story_domains(tmp_path, "000_00002", set()) == {"a.example", "b.example"}
