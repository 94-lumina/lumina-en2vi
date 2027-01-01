import json
import threading
import urllib.error
import urllib.request

import pytest

from envi.data import synth
from envi.review import server, store


def record(doc, pos, en="Run.", vi="Chạy đi.", style="rough", flags=()):
    return {"doc_id": doc, "pos": pos, "speaker": "Nora", "en": en, "vi": vi, "style": style,
            "source": "deepseek-flash", "tier": "public", "flags": list(flags)}


def doc(pos):
    return f"s{(pos - 1) // 12:02d}"  # scenes of twelve lines


def data_rows(page):
    return [line for line in page["text"].split("\n") if line and not line.startswith("#")]


@pytest.fixture
def scenes(tmp_path):
    records = [record(doc(i), i, en=f"Line {i}.", vi=f"Câu {i}.") for i in range(1, 251)]
    records[1]["flags"] = ["register"]
    path = tmp_path / "scenes.jsonl"
    path.write_bytes("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode())
    return path


def row(pos, en=None, vi=None, style="rough", speaker="Nora"):
    return f"{doc(pos)}:{pos} ||| {style} ||| {speaker} ||| {en or f'Line {pos}.'} ||| {vi or f'Câu {pos}.'}"


def test_pages_hold_whole_scenes_of_about_a_hundred_lines(scenes):
    reviews = store.Store(scenes)
    pages = [reviews.page(n) for n in (1, 2, 3)]
    assert (pages[0]["pages"], pages[0]["total"]) == (3, 250)
    assert [len(p["lines"]) for p in pages] == [108, 108, 34]
    assert data_rows(pages[0])[0] == row(1)
    assert pages[1]["lines"][0]["id"] == "s09:109"
    with pytest.raises(store.ReviewError):
        reviews.page(4)


def test_new_scenes_do_not_move_earlier_pages(scenes):
    before = store.Store(scenes).page(2)["text"]
    with scenes.open("ab") as handle:
        handle.write("".join(json.dumps(record("b", i)) + "\n" for i in range(80)).encode())
    assert store.Store(scenes).page(2)["text"] == before


def test_each_scene_is_introduced_with_its_setting_and_forms_of_address(tmp_path):
    spec = synth.sample_spec("rough", 3, "rough-00003")
    first, second = spec.characters
    records = [{**record("rough-00003", 1), "speaker": first.name}, {**record("rough-00003", 2), "speaker": second.name}]
    path = tmp_path / "scenes.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")

    page = store.Store(path).page(1)

    header = page["text"].split("\n")[0]
    assert header.startswith("# rough-00003")
    for part in (spec.setting, spec.situation, first.name, f"{first.self_form}/{first.other_form}"):
        assert part in header
    assert page["notes"]["rough-00003"] in header


def test_a_scene_that_cannot_be_rebuilt_gets_no_invented_context(tmp_path):
    path = tmp_path / "scenes.jsonl"
    path.write_text(json.dumps({**record("rough-00003", 1), "speaker": "Stranger"}) + "\n", encoding="utf-8")
    page = store.Store(path).page(1)
    assert page["text"].split("\n")[0] == "# rough-00003"
    assert page["notes"] == {}


def test_pasting_a_page_back_unchanged_changes_nothing(scenes):
    reviews = store.Store(scenes)
    before = scenes.read_bytes()
    assert reviews.save(reviews.page(1)["text"]) == []
    assert scenes.read_bytes() == before
    assert not (scenes.parent / "scenes.original.jsonl").exists()


def test_preview_lists_changes_without_writing(scenes):
    before = scenes.read_bytes()
    changes = store.Store(scenes).preview(row(2, vi="Câu hai."))
    assert changes == [{"id": "s00:2", "field": "vi", "old": "Câu 2.", "new": "Câu hai."}]
    assert scenes.read_bytes() == before


def test_saving_rewrites_only_the_edited_lines(scenes):
    before = scenes.read_bytes().split(b"\n")
    store.Store(scenes).save(row(2, vi="Câu hai.") + "\n" + row(5, en="Line five."))
    after = scenes.read_bytes().split(b"\n")
    assert len(after) == len(before)
    assert [i for i, (a, b) in enumerate(zip(before, after)) if a != b] == [1, 4]
    edited = json.loads(after[1])
    assert edited == {**json.loads(before[1]), "vi": "Câu hai.", "flags": []}
    assert json.loads(after[4])["en"] == "Line five."
    assert b"\r" not in scenes.read_bytes()


def test_the_first_version_and_every_edit_are_kept(scenes):
    original = scenes.read_bytes()
    reviews = store.Store(scenes)
    reviews.save(row(2, vi="Lần một."))
    reviews.save(row(2, vi="Lần hai."))
    assert (scenes.parent / "scenes.original.jsonl").read_bytes() == original
    history = [json.loads(line) for line in (scenes.parent / "edits.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(e["old"], e["new"]) for e in history] == [("Câu 2.", "Lần một."), ("Lần một.", "Lần hai.")]
    assert len(list((scenes.parent / "backups").iterdir())) == 2


def test_only_recent_backups_are_kept(scenes):
    reviews = store.Store(scenes)
    for number in range(store.BACKUPS + 5):
        reviews.save(row(2, vi=f"Lần {number}."))
    assert len(list((scenes.parent / "backups").iterdir())) == store.BACKUPS


@pytest.mark.parametrize("bad", [
    "s00:2 ||| rough ||| Nora ||| Line 2.",
    "s00:999 ||| rough ||| Nora ||| Line. ||| Câu.",
    row(2, style="epic"),
    row(2, speaker="Bianca"),
    "s00:2 ||| rough ||| Nora ||| Line 2. ||| ",
    row(2, vi="Một.") + "\n" + row(2, vi="Hai."),
    "Here are the corrected lines:",
    row(2, vi="Hai dòng\u2028trong một."),
])
def test_one_bad_line_stops_the_whole_save(scenes, bad):
    before = scenes.read_bytes()
    with pytest.raises(store.ReviewError):
        store.Store(scenes).save(row(3, vi="Câu ba.") + "\n" + bad)
    assert scenes.read_bytes() == before


def test_chat_wrapping_around_the_lines_is_ignored(scenes):
    pasted = "\ufeff```text\r\n" + row(2, vi="Câu hai.") + "\r\n\r\n```\r\n"
    assert len(store.Store(scenes).save(pasted)) == 1


def test_a_save_stops_if_the_file_changed_meanwhile(scenes, monkeypatch):
    reviews = store.Store(scenes)
    read = reviews._read

    def read_then_append():
        result = read()
        with scenes.open("ab") as handle:
            handle.write((json.dumps(record("b", 1)) + "\n").encode())
        return result

    monkeypatch.setattr(reviews, "_read", read_then_append)
    with pytest.raises(store.ReviewError):
        reviews.save(row(2, vi="Câu hai."))
    lines = scenes.read_bytes().split(b"\n")
    assert len(lines) == 252 and "Câu 2." in lines[1].decode()


def test_reviewed_pages_are_remembered_in_a_separate_file(scenes):
    before = scenes.read_bytes()
    store.Store(scenes).set_reviewed(2, True)
    assert scenes.read_bytes() == before
    again = store.Store(scenes)
    assert again.page(2)["reviewed"] and not again.page(1)["reviewed"]
    assert again.page(1)["reviewed_pages"] == [2]
    assert json.loads((scenes.parent / "reviewed.json").read_text(encoding="utf-8"))["pages"]["2"]["lines"] == 108
    again.set_reviewed(2, False)
    assert not again.page(2)["reviewed"]


def test_a_page_that_gained_lines_is_not_reviewed_any_more(scenes):
    reviews = store.Store(scenes)
    reviews.set_reviewed(3, True)
    with scenes.open("ab") as handle:
        handle.write((json.dumps(record("b", 1)) + "\n").encode())
    assert not reviews.page(3)["reviewed"]


def test_web_serves_pages_and_saves_only_requests_from_itself(scenes):
    httpd = server.create(store.Store(scenes), port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_port}"

    def call(path, body=None, headers=None):
        data = None if body is None else json.dumps(body).encode()
        headers = {"Content-Type": "application/json", **(headers or {})}
        with urllib.request.urlopen(urllib.request.Request(base + path, data, headers)) as response:
            return response.read()

    try:
        assert b"<textarea" in call("/")
        assert json.loads(call("/api/page?number=1"))["total"] == 250
        saved = json.loads(call("/api/save", {"text": row(2, vi="Câu hai.")}))
        assert len(saved["changes"]) == 1
        for headers in ({"Origin": "http://example.com"}, {"Content-Type": "text/plain"}):
            with pytest.raises(urllib.error.HTTPError) as error:
                call("/api/save", {"text": row(3, vi="Câu ba.")}, headers)
            assert error.value.code == 403
        with pytest.raises(urllib.error.HTTPError) as error:
            call("/api/save", {"text": "nonsense"})
        assert error.value.code == 400 and b"errors" in error.value.read()
        assert "Câu 3." in scenes.read_text(encoding="utf-8")
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_a_line_may_move_to_the_other_speaker_of_its_scene(scenes):
    records = [record("s", 1), {**record("s", 2), "speaker": "Bianca"}]
    scenes.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    changes = store.Store(scenes).save("s:2 ||| rough ||| Nora ||| Run. ||| Chạy đi.")
    assert changes == [{"id": "s:2", "field": "speaker", "old": "Bianca", "new": "Nora"}]
    assert json.loads(scenes.read_text(encoding="utf-8").split("\n")[1])["speaker"] == "Nora"
