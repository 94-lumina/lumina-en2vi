"""Import reviewed story files as synthetic dialogue.

Usage: python -I -m envi.data.stories FOLDER [--skip NUMBER ...] [--replace]
Reads FOLDER/stories/*.txt and writes data/synthetic/stories/scenes.jsonl. A scene starts with
`# S001 | ...` and holds lines `S001-01 | style | speaker | English | Vietnamese`.

Two faults of the files are repaired on the way. A name called out at the start or end of a line
and missing from the Vietnamese is put back; a line that lost a name elsewhere is flagged, so it
is not trained on. A casual scene that uses the rude pronouns is taken as rough.
"""

import argparse
import json
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from envi.data.tokenizer import STYLES

SOURCE = "reviewed-stories"
OUTPUT = Path("data/synthetic/stories/scenes.jsonl")
SCENE = re.compile(r"^# (S\d+) \|")
LINE = re.compile(r"^(S\d+)-(\d+)$")
# "Mày" also means eyebrow or fiddle, and "tao" is part of words for refinement.
NOT_PRONOUNS = re.compile(r"(lông|chân|mặt|nhíu|cau|chau) mày|mày mò|(thanh tao|tao nhã)")
RUDE = re.compile(r"\b(tao|mày)\b")


def _parse(path: Path) -> list[dict]:
    records, scene = [], None
    for number, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = raw.strip()
        if started := SCENE.match(line):
            scene = started.group(1)
            continue
        # Anything before the first scene describes the story.
        if not line or scene is None:
            continue
        fields = [field.strip() for field in line.split("|")]
        place = LINE.match(fields[0])
        if (
            len(fields) != 5 or not place or place.group(1) != scene
            or fields[1] not in STYLES or not all(fields)
        ):
            raise ValueError(f"{path.name}:{number}: not a line of scene {scene}: {line[:80]}")
        _, style, speaker, en, vi = fields
        records.append({
            "doc_id": f"{path.stem}:{scene}", "pos": int(place.group(2)), "speaker": speaker, "en": en, "vi": vi,
            "style": style, "source": SOURCE, "tier": "public", "flags": [],
        })
    return records


def _fold(text: str) -> str:
    """Without case and accents: a name may gain them in Vietnamese (Bao, Bảo)."""
    decomposed = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def _lower_first(text: str, names: set[str]) -> str:
    """As it reads after a name and a comma; a proper noun keeps its capital."""
    words = text.split()
    first = words[0].strip(",.!?…—-")
    proper = first in names or (len(words) > 1 and words[1][:1].isupper())
    return text if proper else text[:1].lower() + text[1:]


def _put_back(record: dict, name: str, names: set[str]) -> bool:
    """Call the name again where the English calls it, if that is at either end of the line."""
    en, vi = record["en"], record["vi"]
    if re.search(rf", {re.escape(name)}[.!?…]*$", en):
        end = len(vi.rstrip(".!?…"))
        record["vi"] = f"{vi[:end]}, {name}{vi[end:]}"
    elif started := re.match(rf"{re.escape(name)}([,!—])", en):
        mark = started.group(1)
        rest = vi if mark == "!" else _lower_first(vi, names)
        record["vi"] = f"{name}{mark}{'' if mark == '—' else ' '}{rest}"
    else:
        return False
    return True


def _restore_names(records: list[dict]) -> None:
    names = {record["speaker"] for record in records}
    folded = {name: re.compile(rf"\b{re.escape(_fold(name))}\b") for name in names}
    called = re.compile(rf"\b({'|'.join(map(re.escape, sorted(names, key=len, reverse=True)))})\b")
    for record in records:
        for name in dict.fromkeys(called.findall(record["en"])):
            if not folded[name].search(_fold(record["vi"])) and not _put_back(record, name, names):
                record["flags"] = ["name-dropped"]


def _retag_rude_scenes(records: list[dict]) -> None:
    rude = {
        record["doc_id"] for record in records
        if record["style"] == "casual" and RUDE.search(NOT_PRONOUNS.sub("", record["vi"].lower()))
    }
    for record in records:
        if record["doc_id"] in rude and record["style"] == "casual":
            record["style"] = "rough"


def read(folder: Path, skip: Sequence[str] = ()) -> list[dict]:
    """The records of every story file, except those whose number is in `skip`."""
    paths = sorted((Path(folder) / "stories").glob("*.txt"))
    numbers = {path.name.split("_")[0] for path in paths}
    if unknown := sorted(set(skip) - numbers):
        raise ValueError(f"no story file has the number {', '.join(unknown)}")
    records = [record for path in paths if path.name.split("_")[0] not in skip for record in _parse(path)]
    if not records:
        raise ValueError(f"no story lines in {folder}")
    _restore_names(records)
    _retag_rude_scenes(records)
    return records


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="envi.data.stories", description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--skip", nargs="+", default=[], help="file numbers to leave out, such as 47 48")
    parser.add_argument("--replace", action="store_true", help="write over an imported file that differs")
    args = parser.parse_args(argv)

    records = read(args.folder, args.skip)
    text = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    # The imported file may since have been corrected in the review page.
    if OUTPUT.exists() and OUTPUT.read_text(encoding="utf-8") != text and not args.replace:
        raise SystemExit(f"{OUTPUT.as_posix()} differs from these files; give --replace to write over it")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(text, encoding="utf-8", newline="\n")
    scenes = len({record["doc_id"] for record in records})
    styles = dict(Counter(record["style"] for record in records))
    flagged = sum(bool(record["flags"]) for record in records)
    print(f"{len(records)} lines in {scenes} scenes, {flagged} flagged: {styles}")


if __name__ == "__main__":
    main()
