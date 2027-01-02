"""Turn the translated English files into training records.

Usage: python -I -m envi.data.translated [FOLDER]
Reads every CSV in FOLDER (default data/translate) and writes data/synthetic/translated/lines.jsonl.
Rows without Vietnamese are skipped. Each row is a document of its own: the lines were collected
one by one and are not each other's context.
"""

import argparse
import csv
import json
from pathlib import Path

from envi.data.tokenizer import STYLES

FOLDER = Path("data/translate")
OUTPUT = Path("data/synthetic/translated/lines.jsonl")


def convert(folder: Path, out: Path) -> int:
    records = []
    for path in sorted(folder.glob("*.csv")):
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                vietnamese = (row["vietnamese"] or "").strip()
                if not vietnamese:
                    continue
                if row["style"] not in STYLES:
                    raise SystemExit(f"{path.name} {row['id']}: unknown style {row['style']!r}")
                records.append({
                    "doc_id": row["id"], "pos": 0, "en": row["english"].strip(), "vi": vietnamese,
                    "style": row["style"], "tier": "public", "source": row["source"], "flags": [],
                })
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8", newline="\n"
    )
    return len(records)


def main() -> None:
    parser = argparse.ArgumentParser(prog="envi.data.translated", description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=FOLDER)
    args = parser.parse_args()
    if not (count := convert(args.folder, OUTPUT)):
        raise SystemExit(f"no translated rows in {args.folder.as_posix()}")
    print(f"{count} lines written to {OUTPUT.as_posix()}")


if __name__ == "__main__":
    main()
