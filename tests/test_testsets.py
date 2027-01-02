"""Format checks for the hand-reviewed test sets."""

import csv
import itertools
import re
import unicodedata
from pathlib import Path

from envi.markup import parse_glossary, protected_tokens

PATH = Path(__file__).parent.parent / "testsets" / "dialogue.csv"
COLUMNS = ["id", "scene", "setting", "speaker", "style", "english", "vietnamese", "reviewed"]
STYLES = {"neutral", "casual", "formal", "rough", "epic", "older_male", "younger_to_male"}


def load():
    with PATH.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == COLUMNS
        return list(reader)


def test_rows_are_complete_and_well_formed():
    rows = load()
    assert len({row["id"] for row in rows}) == len(rows)
    for row in rows:
        assert all(row[column] for column in COLUMNS if column != "reviewed"), row["id"]
        assert row["style"] in STYLES, row["id"]
        assert unicodedata.is_normalized("NFC", row["vietnamese"]), row["id"]


def test_scenes_are_contiguous_so_previous_lines_give_context():
    scenes = [scene for scene, _ in itertools.groupby(row["scene"] for row in load())]
    assert len(scenes) == len(set(scenes))


def test_every_style_is_covered():
    assert {row["style"] for row in load()} == STYLES


def test_english_lines_are_unique():
    english = [row["english"] for row in load()]
    assert len(english) == len(set(english))


STYLE_PATH = PATH.parent / "style_contrast.csv"
STYLE_COLUMNS = ["id", "source", "style", "english", "vietnamese", "reviewed"]


def load_style_groups():
    with STYLE_PATH.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == STYLE_COLUMNS
        rows = list(reader)
    assert len({row["id"] for row in rows}) == len(rows)
    groups = [list(group) for _, group in itertools.groupby(rows, key=lambda row: row["source"])]
    assert len(groups) == len({row["source"] for row in rows}), "a source is split up"
    return groups


def test_every_source_line_has_each_style_once():
    for group in load_style_groups():
        assert sorted(row["style"] for row in group) == sorted(STYLES), group[0]["source"]
        assert len({row["english"] for row in group}) == 1, group[0]["source"]


def test_style_translations_really_differ():
    for group in load_style_groups():
        for row in group:
            assert row["vietnamese"], row["id"]
            assert unicodedata.is_normalized("NFC", row["vietnamese"]), row["id"]
        assert len({row["vietnamese"] for row in group}) >= 4, group[0]["source"]


def test_style_sources_are_unique():
    english = [group[0]["english"] for group in load_style_groups()]
    assert len(english) == len(set(english))


MARKUP_PATH = PATH.parent / "markup.csv"
MARKUP_COLUMNS = ["id", "kind", "style", "english", "vietnamese", "reviewed"]
def load_markup():
    with MARKUP_PATH.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == MARKUP_COLUMNS
        return list(reader)


def test_markup_set_is_complete():
    rows = load_markup()
    assert len(rows) == 100
    assert len({row["id"] for row in rows}) == len(rows)
    assert len({row["english"] for row in rows}) == len(rows)
    for row in rows:
        assert row["kind"] in {"markup", "cutoff"}, row["id"]
        assert row["style"] in STYLES, row["id"]
        assert row["vietnamese"], row["id"]
        assert unicodedata.is_normalized("NFC", row["vietnamese"]), row["id"]


def test_protected_tokens_survive_translation():
    for row in load_markup():
        english = protected_tokens(row["english"])
        assert protected_tokens(row["vietnamese"]) == english, row["id"]
        assert bool(english) == (row["kind"] == "markup"), row["id"]


def test_cut_off_lines_stay_cut_off():
    for row in load_markup():
        if row["kind"] == "cutoff":
            finished = row["english"].endswith((".", "?", "!")) and not row["english"].endswith("...")
            assert not finished, row["id"]
            english_open = row["english"].endswith(("...", "-"))
            assert row["vietnamese"].endswith(("...", "-")) == english_open, row["id"]
            if not english_open:
                assert not row["vietnamese"].endswith((".", "?", "!")), row["id"]


GLOSSARY_PATH = PATH.parent / "glossary.csv"
GLOSSARY_COLUMNS = ["id", "glossary", "style", "english", "vietnamese", "reviewed"]


def load_glossary():
    with GLOSSARY_PATH.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == GLOSSARY_COLUMNS
        return list(reader)


def test_glossary_set_is_complete():
    rows = load_glossary()
    assert len(rows) == 100
    assert len({row["id"] for row in rows}) == len(rows)
    assert len({row["english"] for row in rows}) == len(rows)
    for row in rows:
        assert row["style"] in STYLES, row["id"]
        assert unicodedata.is_normalized("NFC", row["vietnamese"]), row["id"]


def test_listed_terms_appear_on_both_sides():
    for row in load_glossary():
        for source, target in parse_glossary(row["glossary"]):
            assert re.search(rf"(?<!\w){re.escape(source)}(?!\w)", row["english"], re.I), (row["id"], source)
            assert target.casefold() in row["vietnamese"].casefold(), (row["id"], target)


def test_a_term_is_translated_the_same_way_everywhere():
    targets = {}
    for row in load_glossary():
        for source, target in parse_glossary(row["glossary"]):
            assert targets.setdefault(source.casefold(), target) == target, (row["id"], source)


PROBE_PATH = PATH.parent / "probe.csv"
PROBE_COLUMNS = ["id", "group", "style", "term", "held_out", "english", "vietnamese", "reviewed"]


def load_probe():
    with PROBE_PATH.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == PROBE_COLUMNS
        return list(reader)


def test_probe_set_is_complete():
    rows = load_probe()
    assert len(rows) == 100
    assert len({row["id"] for row in rows}) == len(rows)
    english = {row["english"] for row in rows}
    assert len(english) == len(rows)
    assert not english & {row["english"] for row in load() + load_markup() + load_glossary()}
    assert {row["group"] for row in rows} == {"word", "phrase", "to", "casing"}
    for row in rows:
        assert row["style"] in STYLES, row["id"]
        assert row["held_out"] in {"yes", "no"}, row["id"]
        assert row["vietnamese"] and unicodedata.is_normalized("NFC", row["vietnamese"]), row["id"]


def test_probe_terms_are_in_their_lines_and_held_out_ones_stay_apart():
    rows = load_probe()
    for row in rows:
        if row["group"] in {"word", "phrase"}:
            assert row["term"].casefold() in row["english"].casefold(), row["id"]
    held = {row["term"].casefold() for row in rows if row["held_out"] == "yes"}
    listed = {row["english"].casefold() for row in rows if row["held_out"] == "no"}
    assert held
    assert not [(term, line) for term in held for line in listed if re.search(rf"\b{re.escape(term)}\b", line)]
