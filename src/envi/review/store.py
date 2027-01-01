"""Read pages of a scenes file and write corrections back without damaging it.

A page holds whole scenes, at least PAGE_SIZE lines of them, so no line loses its context.

Next to scenes.jsonl:
  reviewed.json          pages marked as reviewed
  edits.jsonl            every change ever saved, with the old value
  scenes.original.jsonl  the file as it was before the first change
  backups/               the file as it was before each of the latest saves
"""

import json
import os
import shutil
import threading
import unicodedata
from datetime import datetime
from pathlib import Path

from envi.data import synth

PAGE_SIZE = 100
BACKUPS = 20
SEPARATOR = "|||"
EDITABLE = ("speaker", "en", "vi")
FIXED = ("style",)


class ReviewError(Exception):
    """Why nothing was written; one message for each problem."""

    def __init__(self, *errors: str):
        super().__init__("; ".join(errors))
        self.errors = list(errors)


def _id(record: dict) -> str:
    return f"{record['doc_id']}:{record['pos']}"


def _pages(records: list[dict]) -> list[tuple[int, int]]:
    """(start, end) of each page. New scenes at the end of the file move no earlier page."""
    pages, start = [], 0
    for end in range(1, len(records) + 1):
        scene_over = end == len(records) or records[end]["doc_id"] != records[end - 1]["doc_id"]
        if scene_over and (end - start >= PAGE_SIZE or end == len(records)):
            pages.append((start, end))
            start = end
    return pages or [(0, 0)]


def _scene_note(doc_id: str, speakers: set[str]) -> str | None:
    """Setting and forms of address of a generated scene, rebuilt from its id.

    None if the rebuilt characters are not the ones speaking: better no context than a wrong one.
    """
    group, _, number = doc_id.rpartition("-")
    if group not in synth.WORLDS or not number.isdigit():
        return None
    spec = synth.sample_spec(group, int(number), doc_id)
    if not speakers <= {c.name for c in spec.characters}:
        return None
    cast = "; ".join(f"{c.name} ({c.gender}, {c.role}) xưng {c.self_form}/{c.other_form}" for c in spec.characters)
    return " · ".join((spec.genre, spec.setting, spec.situation, f"mood: {spec.mood}", spec.relation, cast))


def _text_line(record: dict) -> str:
    values = (_id(record), record["style"], record["speaker"], record["en"], record["vi"])
    return f" {SEPARATOR} ".join(values)


def _write_atomic(path: Path, data: bytes) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _stamp(path: Path) -> tuple[int, int]:
    status = path.stat()
    return status.st_mtime_ns, status.st_size


class Store:
    def __init__(self, path: Path):
        self.path = Path(path)
        folder = self.path.parent
        self.reviewed_path = folder / "reviewed.json"
        self.history_path = folder / "edits.jsonl"
        self.original_path = folder / f"{self.path.stem}.original.jsonl"
        self.backup_folder = folder / "backups"
        self._lock = threading.Lock()

    def _read(self) -> tuple[list[bytes], list[dict], tuple[int, int]]:
        """The file's lines as bytes, their records, and what the file looked like."""
        stamp = _stamp(self.path)
        # Only "\n" ends a line: text may legally hold other separators.
        lines = self.path.read_bytes().split(b"\n")
        if lines and not lines[-1]:
            lines.pop()
        try:
            records = [json.loads(line) for line in lines]
        except ValueError as error:
            raise ReviewError(f"{self.path.name} has a broken line: {error}") from error
        return lines, records, stamp

    def _reviewed(self) -> dict:
        if not self.reviewed_path.exists():
            return {}
        return json.loads(self.reviewed_path.read_text(encoding="utf-8"))["pages"]

    def page(self, number: int) -> dict:
        _, records, _ = self._read()
        pages = _pages(records)
        if not 1 <= number <= len(pages):
            raise ReviewError(f"there is no page {number}; pages go from 1 to {len(pages)}")
        chosen = records[slice(*pages[number - 1])]
        scenes: dict[str, list[dict]] = {}
        for r in chosen:
            scenes.setdefault(r["doc_id"], []).append(r)
        notes, text = {}, []
        for doc_id, lines in scenes.items():
            note = _scene_note(doc_id, {r["speaker"] for r in lines})
            if note:
                notes[doc_id] = note
            text += [f"# {doc_id} · {note}" if note else f"# {doc_id}", *map(_text_line, lines), ""]
        marks = self._reviewed()
        # A page that has gained lines since it was marked needs another look.
        done = [
            n for n, (first, last) in enumerate(pages, start=1)
            if str(n) in marks and marks[str(n)]["lines"] >= last - first
        ]
        return {
            "number": number,
            "pages": len(pages),
            "total": len(records),
            "lines": [
                {"id": _id(r), "scene": r["doc_id"], **{key: r[key] for key in (*FIXED, *EDITABLE)},
                 "flags": r.get("flags", [])}
                for r in chosen
            ],
            "notes": notes,
            "text": "\n".join(text).rstrip("\n"),
            "reviewed": number in done,
            "reviewed_pages": done,
        }

    def set_reviewed(self, number: int, reviewed: bool) -> None:
        with self._lock:
            lines = len(self.page(number)["lines"])
            pages = self._reviewed()
            if reviewed:
                pages[str(number)] = {"lines": lines, "time": datetime.now().isoformat(timespec="seconds")}
            else:
                pages.pop(str(number), None)
            data = json.dumps({"page_size": PAGE_SIZE, "pages": pages}, indent=1) + "\n"
            _write_atomic(self.reviewed_path, data.encode("utf-8"))

    def _changes(self, pasted: str, records: list[dict]) -> list[tuple[int, str, str]]:
        """(line number in the file, field, new value) for each difference. All or nothing."""
        where = {_id(record): number for number, record in enumerate(records)}
        changes, errors, seen = [], [], set()
        speakers: dict[str, set[str]] = {}
        for record in records:
            speakers.setdefault(record["doc_id"], set()).add(record["speaker"])
        text = unicodedata.normalize("NFC", pasted.replace("\ufeff", "").replace("\r\n", "\n"))
        for row, line in enumerate(text.split("\n"), start=1):
            line = line.strip(" ")
            if not line or line.startswith(("```", "#")):
                continue
            parts = [part.strip() for part in line.split(SEPARATOR)]
            if len(parts) != 5:
                errors.append(f"row {row}: expected 5 parts separated by {SEPARATOR}, found {len(parts)}")
                continue
            key, style, speaker, en, vi = parts
            number = where.get(key)
            if number is None:
                errors.append(f"row {row}: no line with id {key!r}")
                continue
            if key in seen:
                errors.append(f"row {row}: {key} appears twice")
            seen.add(key)
            record = records[number]
            if style != record["style"]:
                errors.append(f"row {row}: style of {key} must stay {record['style']!r}")
            # A line may belong to another character, but only to one who is in the scene.
            names = speakers[record["doc_id"]]
            if speaker not in names:
                errors.append(f"row {row}: speaker of {key} must be one of {', '.join(sorted(names))}")
                continue
            for field, value in zip(EDITABLE, (speaker, en, vi)):
                if not value:
                    errors.append(f"row {row}: {field} of {key} is empty")
                elif any(unicodedata.category(c) in ("Cc", "Zl", "Zp") for c in value):
                    errors.append(f"row {row}: {field} of {key} holds a line break or control character")
                elif value != record[field]:
                    changes.append((number, field, value))
        if errors:
            raise ReviewError(*errors)
        return changes

    @staticmethod
    def _describe(changes: list[tuple[int, str, str]], records: list[dict]) -> list[dict]:
        return [
            {"id": _id(records[number]), "field": field, "old": records[number][field], "new": value}
            for number, field, value in changes
        ]

    def preview(self, pasted: str) -> list[dict]:
        _, records, _ = self._read()
        return self._describe(self._changes(pasted, records), records)

    def save(self, pasted: str) -> list[dict]:
        with self._lock:
            lines, records, stamp = self._read()
            changes = self._changes(pasted, records)
            if not changes:
                return []
            described = self._describe(changes, records)

            updated = list(lines)
            for number, field, value in changes:
                records[number][field] = value
                # A corrected line is no longer suspect, so the dataset build takes it.
                records[number]["flags"] = []
                updated[number] = json.dumps(records[number], ensure_ascii=False).encode("utf-8")
            data = b"".join(line + b"\n" for line in updated)
            # Read the result back before it replaces anything.
            if [_id(json.loads(line)) for line in data.split(b"\n")[:-1]] != [_id(r) for r in records]:
                raise ReviewError("the new file would not match the old one; nothing was written")

            self._back_up()
            if _stamp(self.path) != stamp:
                raise ReviewError(f"{self.path.name} changed while saving; reload the page and try again")
            _write_atomic(self.path, data)

            now = datetime.now().isoformat(timespec="seconds")
            with self.history_path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write("".join(json.dumps({"time": now, **c}, ensure_ascii=False) + "\n" for c in described))
            return described

    def _back_up(self) -> None:
        if not self.original_path.exists():
            shutil.copyfile(self.path, self.original_path)
        self.backup_folder.mkdir(exist_ok=True)
        stamp = f"{datetime.now():%Y%m%d-%H%M%S-%f}"
        # The clock can give two quick saves the same time.
        number = 0
        while (copy := self.backup_folder / f"{self.path.stem}.{stamp}-{number:03d}.jsonl").exists():
            number += 1
        shutil.copyfile(self.path, copy)
        for old in sorted(self.backup_folder.glob(f"{self.path.stem}.*.jsonl"))[:-BACKUPS]:
            old.unlink()
