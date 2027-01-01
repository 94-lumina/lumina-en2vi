"""Importing reviewed story files."""

import json

import pytest

from envi.data import stories

SCENE = """Tên truyện: A | Thể loại: B
Bối cảnh: C

# S001 | epic | Title | drama | a hall | a request | mood: warm | notes | A (female) xưng ta/ngươi
S001-01 | epic | Seth | Lady Thea. | Thưa ngài Thea.
S001-02 | epic | Thea | Rise, Seth. | Đứng dậy đi, Seth.

# S002 | couple (older_male, younger_to_male) | Title | game | stairs | gel | mood: warm | notes | names
S002-01 | older_male | Darius | Hold still. | Đứng yên em.
S002-02 | younger_to_male | Tessa | It stings! | Rát quá anh!
"""


def folder_of(tmp_path, **files):
    (tmp_path / "in" / "stories").mkdir(parents=True)
    for name, text in files.items():
        (tmp_path / "in" / "stories" / f"{name}.txt").write_text(text, encoding="utf-8")
    return tmp_path / "in"


def test_lines_become_records_of_their_scene(tmp_path):
    records = stories.read(folder_of(tmp_path, **{"01_myth": SCENE}))
    assert records[1] == {
        "doc_id": "01_myth:S001", "pos": 2, "speaker": "Thea", "en": "Rise, Seth.", "vi": "Đứng dậy đi, Seth.",
        "style": "epic", "source": "reviewed-stories", "tier": "public", "flags": [],
    }
    assert [r["style"] for r in records] == ["epic", "epic", "older_male", "younger_to_male"]
    assert records[2]["doc_id"] == "01_myth:S002"


def test_skipped_files_are_left_out(tmp_path):
    folder = folder_of(tmp_path, **{"01_myth": SCENE, "47_steam": SCENE})
    assert {r["doc_id"].split(":")[0] for r in stories.read(folder, skip=["47"])} == {"01_myth"}


def test_a_skip_that_matches_no_file_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="48"):
        stories.read(folder_of(tmp_path, **{"01_myth": SCENE}), skip=["48"])


@pytest.mark.parametrize("line", [
    "S002-03 | younger_to_male | Tessa | Only English.",
    "S002-03 | shouting | Tessa | Hey. | Này.",
    "S001-03 | epic | Seth | Wrong scene. | Sai cảnh.",
    "S002-03 | epic | Seth |  | Trống.",
    "a stray note",
])
def test_a_bad_line_is_reported_with_its_place(tmp_path, line):
    folder = folder_of(tmp_path, **{"01_myth": SCENE + line + "\n"})
    with pytest.raises(ValueError, match=r"01_myth\.txt:11"):
        stories.read(folder)


def test_the_command_writes_the_records_and_keeps_edits(tmp_path, monkeypatch):
    folder = folder_of(tmp_path, **{"01_myth": SCENE})
    monkeypatch.chdir(tmp_path)
    stories.main([str(folder)])
    out = tmp_path / "data" / "synthetic" / "stories" / "scenes.jsonl"
    assert len([json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]) == 4
    stories.main([str(folder)])

    out.write_text(out.read_text(encoding="utf-8").replace("Rát quá", "Đau quá"), encoding="utf-8")
    with pytest.raises(SystemExit, match="--replace"):
        stories.main([str(folder)])
    assert "Đau quá" in out.read_text(encoding="utf-8")
    stories.main([str(folder), "--replace"])
    assert "Rát quá" in out.read_text(encoding="utf-8")


def scene(style, *pairs, names=("Darius", "Klara")):
    lines = [f"# S001 | {style} | Title"]
    for number, (en, vi) in enumerate(pairs, 1):
        lines.append(f"S001-{number:02} | {style} | {names[number % len(names)]} | {en} | {vi}")
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize(("en", "vi", "fixed"), [
    ("Thanks, Darius.", "Cảm ơn anh.", "Cảm ơn anh, Darius."),
    ("Rip harder, Klara!", "Xé mạnh tay lên cậu!", "Xé mạnh tay lên cậu, Klara!"),
    ("Stay, Darius", "Ở lại đi", "Ở lại đi, Darius"),
    ("Klara, sit down.", "Em ngồi xuống đi.", "Klara, em ngồi xuống đi."),
    ("Darius! Run!", "Chạy đi!", "Darius! Chạy đi!"),
    ("Klara—wait.", "Khoan đã.", "Klara—khoan đã."),
    ("Klara, the Heavenly Court is here.", "Thiên Đình tới rồi.", "Klara, Thiên Đình tới rồi."),
])
def test_a_name_called_out_is_put_back(tmp_path, en, vi, fixed):
    record = stories.read(folder_of(tmp_path, **{"01_a": scene("casual", (en, vi), ("Hi.", "Chào."))}))[0]
    assert (record["vi"], record["flags"]) == (fixed, [])


def test_a_line_that_lost_a_name_elsewhere_is_flagged(tmp_path):
    folder = folder_of(tmp_path, **{"01_a": scene(
        "casual",
        ("Tell Klara I left.", "Nói là tôi đi rồi."),
        ("Bao told Klara.", "Bảo nói với Klara rồi."),
        names=("Bao", "Klara"),
    )})
    assert [r["flags"] for r in stories.read(folder)] == [["name-dropped"], []]


def test_a_casual_scene_in_rude_pronouns_becomes_rough(tmp_path):
    folder = folder_of(tmp_path, **{
        "01_a": scene("casual", ("Hi.", "Chào."), ("Give it.", "Đưa tao đây.")),
        "02_b": scene("casual", ("Your brow.", "Lông mày cậu kìa."), ("Fiddling?", "Đang mày mò à?")),
    })
    assert [r["style"] for r in stories.read(folder)] == ["rough", "rough", "casual", "casual"]
