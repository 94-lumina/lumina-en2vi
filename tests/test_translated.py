"""Lines translated from the English files become training records."""

import csv
import json

import pytest

from envi.data import translated

COLUMNS = ["id", "kind", "term", "english", "vietnamese", "style", "note", "source", "source_id"]


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, COLUMNS, restval="")
        writer.writeheader()
        writer.writerows(rows)


def row(number, en, vi, style="neutral", source="tatoeba"):
    return {"id": number, "english": en, "vietnamese": vi, "style": style, "source": source}


def test_each_translated_row_is_a_record_of_its_own(tmp_path):
    write(tmp_path / "a.csv", [row("E1", "Demigod", " Á thần "), row("E2", "Empty", "  ")])
    write(tmp_path / "b.csv", [row("F1", "Lay down.", "Nằm xuống.", "epic", "gutenberg")])
    assert translated.convert(tmp_path, tmp_path / "out" / "lines.jsonl") == 2
    records = [json.loads(line) for line in (tmp_path / "out" / "lines.jsonl").read_text("utf-8").splitlines()]
    assert records[0] == {"doc_id": "E1", "pos": 0, "en": "Demigod", "vi": "Á thần", "style": "neutral",
                          "tier": "public", "source": "tatoeba", "flags": []}
    assert records[1]["doc_id"] == "F1" and records[1]["style"] == "epic" and records[1]["source"] == "gutenberg"


def test_an_unknown_style_stops_the_import(tmp_path):
    write(tmp_path / "a.csv", [row("E1", "Hi.", "Chào.", "poetic")])
    with pytest.raises(SystemExit, match="E1"):
        translated.convert(tmp_path, tmp_path / "lines.jsonl")
