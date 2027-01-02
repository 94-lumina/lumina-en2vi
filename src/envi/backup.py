"""Zip what cannot be made again, or only at a cost: synthetic data, tokenizer, trained models.

Usage: python -m envi backup [--full] [--with-secrets]

The archive goes to backup/. Unpack it at the repository root to restore. Web files and built
datasets are left out, since `prepare` makes them again.
"""

import argparse
import zipfile
from datetime import datetime
from pathlib import Path

RUNS = ("runs/public/base", "runs/public/styles4")
# Enough to translate, to release, and to fine-tune from.
RUN_FILES = ["best.pt", "run.json", "log.jsonl", *(f"ct2/{name}" for name in (
    "config.json", "model.bin", "shared_vocabulary.json", "spm.model"))]
PATTERNS = ["data/synthetic/**/*", "data/tokenizer/*", "data/web/*.domains.txt", "runs/baselines/**/*"]
SECRETS = ["AGENTS.local.md", "local.private-terms"]
REQUIRED = ["data/synthetic/deepseek-flash/scenes.jsonl", "data/tokenizer/spm32000.model",
            *(f"{run}/best.pt" for run in RUNS)]
# Weights hardly shrink, and trying takes long.
STORED = {".pt", ".bin"}


class Incomplete(Exception):
    """A file that the backup is for is not there."""


def _files(root: Path, full: bool, with_secrets: bool) -> list[str]:
    missing = [name for name in REQUIRED if not (root / name).is_file()]
    if missing:
        raise Incomplete(f"missing {', '.join(missing)}")
    names = {
        path.relative_to(root).as_posix()
        for pattern in PATTERNS
        for path in root.glob(pattern)
        # Copies the review page made before each save.
        if path.is_file() and "backups" not in path.relative_to(root).parts
    }
    wanted = [f"{run}/{name}" for run in RUNS for name in [*RUN_FILES, *(["checkpoint.pt"] if full else [])]]
    wanted += SECRETS if with_secrets else []
    names.update(name for name in wanted if (root / name).is_file())
    return sorted(names)


def backup(root: Path, full: bool = False, with_secrets: bool = False) -> Path:
    names = _files(root, full, with_secrets)
    folder = root / "backup"
    folder.mkdir(exist_ok=True)
    stem = f"lumina-en2vi-{datetime.now():%Y-%m-%d-%H%M%S}"
    archive, number = folder / f"{stem}.zip", 1
    while archive.exists():
        number += 1
        archive = folder / f"{stem}-{number}.zip"

    partial = archive.with_suffix(".part")
    try:
        with zipfile.ZipFile(partial, "w") as packed:
            for name in names:
                method = zipfile.ZIP_STORED if Path(name).suffix in STORED else zipfile.ZIP_DEFLATED
                packed.write(root / name, name, compress_type=method)
        with zipfile.ZipFile(partial) as packed:
            if broken := packed.testzip():
                raise OSError(f"{broken} was not written correctly")
        partial.rename(archive)
    finally:
        partial.unlink(missing_ok=True)
    return archive


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="envi backup", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--full", action="store_true", help="also checkpoint.pt, to resume a run (about 2 GB more)")
    parser.add_argument("--with-secrets", action="store_true", help="also the local notes, which hold the API key")
    args = parser.parse_args(argv)
    try:
        archive = backup(Path.cwd(), args.full, args.with_secrets)
    except Incomplete as error:
        parser.error(str(error))
    with zipfile.ZipFile(archive) as packed:
        count = len(packed.namelist())
    print(f"{count} files -> {archive.relative_to(Path.cwd())} ({archive.stat().st_size / 1e6:.0f} MB)")
    print("It is on the same disk as the originals: copy it to another drive or a private cloud.")


if __name__ == "__main__":
    main()
