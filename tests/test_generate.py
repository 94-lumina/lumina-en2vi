"""Tests for bulk generation: parallel, resumable, and careful with money."""

import csv
import json
import urllib.error

import pytest

from envi.data import generate

SCRIPT = json.dumps([{"speaker": "A", "en": "Go."}])
TRANSLATION = json.dumps([{"speaker": "A", "vi": "Đi đi."}], ensure_ascii=False)


def good_chat(messages, sample):
    return SCRIPT if messages[0]["content"].startswith("Write an original") else TRANSLATION


def no_wait(seconds):
    pass


def records(folder):
    return [json.loads(line) for line in (folder / "scenes.jsonl").read_text(encoding="utf-8").splitlines()]


def http_error(code):
    return urllib.error.HTTPError("u", code, "no", None, None)


def test_every_requested_scene_is_written_once(tmp_path):
    summary = generate.run(good_chat, {"epic": 3, "casual": 2}, tmp_path, "t", workers=4)

    ids = sorted(r["doc_id"] for r in records(tmp_path))
    assert ids == ["casual-00001", "casual-00002", "epic-00001", "epic-00002", "epic-00003"]
    assert (summary["written"], summary["lines"], summary["failed"]) == (5, 5, [])


def test_a_second_run_only_adds_what_is_missing(tmp_path):
    generate.run(good_chat, {"epic": 2}, tmp_path, "t")
    with (tmp_path / "scenes.jsonl").open("a", encoding="utf-8") as handle:
        handle.write('{"doc_id": "epic-0')  # cut off by a crash

    summary = generate.run(good_chat, {"epic": 3}, tmp_path, "t")

    assert (summary["done_before"], summary["written"]) == (2, 1)
    assert sorted(r["doc_id"] for r in records(tmp_path)) == ["epic-00001", "epic-00002", "epic-00003"]


def test_network_errors_and_bad_replies_are_retried(tmp_path):
    replies = [http_error(429), "junk"]

    def chat(messages, sample):
        if replies:
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply
        return good_chat(messages, sample)

    summary = generate.run(chat, {"epic": 1}, tmp_path, "t", pause=no_wait)

    assert (summary["written"], summary["failed"]) == (1, [])


def test_a_scene_that_keeps_failing_is_reported(tmp_path):
    summary = generate.run(lambda m, s: "junk", {"epic": 1}, tmp_path, "t", pause=no_wait)

    assert summary["failed"] == ["epic-00001"] and records(tmp_path) == []


@pytest.mark.parametrize("code", [401, 402])
def test_stops_at_once_when_the_key_or_the_money_runs_out(tmp_path, code):
    calls = []

    def chat(messages, sample):
        calls.append(1)
        raise http_error(code)

    with pytest.raises(urllib.error.HTTPError):
        generate.run(chat, {"epic": 50}, tmp_path, "t", workers=2, pause=no_wait)

    assert len(calls) < 10


def test_rating_sample_takes_whole_scenes_from_every_style(tmp_path):
    rows = [
        {"doc_id": f"{style}-{n}", "pos": pos, "speaker": "X", "style": style, "en": "a", "vi": "b", "flags": []}
        for style in ("epic", "casual")
        for n in range(20)
        for pos in range(1, 6)
    ]

    generate.write_sample(rows, tmp_path / "sample.csv", lines=40)

    with (tmp_path / "sample.csv").open(encoding="utf-8-sig", newline="") as handle:
        sample = list(csv.DictReader(handle))
    assert list(sample[0]) == ["scene", "speaker", "style", "en", "vi", "flags", "rating"]
    assert len(sample) == 40 and {r["style"] for r in sample} == {"epic", "casual"}
    assert all(sum(r["scene"] == s for r in sample) == 5 for s in {r["scene"] for r in sample})


def test_default_batch_is_about_fifty_thousand_lines():
    scenes = sum(generate.COUNTS.values())

    assert 45_000 <= scenes * 11 <= 55_000
    assert set(generate.COUNTS) == set(generate.synth.STYLE_GROUPS)
