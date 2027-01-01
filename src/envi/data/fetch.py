"""Download FineTranslations files one at a time, extract their pairs, and delete them.

Usage: python -I -m envi.data.fetch FIRST LAST       (file numbers, both included)
Finished files are skipped and an interrupted one continues, so the same command can be run again.
"""

import argparse
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

REPOSITORY = "HuggingFaceFW/finetranslations"
RAW = Path("data/raw")
OUT = Path("data/web")
ATTEMPTS = 3
MIN_FREE_BYTES = 30 * 10**9  # a download, its output, and room for the dataset build


def prepare(
    numbers: list[int],
    download: Callable[[str], Path],
    extract: Callable[[Path], bool],
    out_dir: Path,
    free_bytes: Callable[[], int],
) -> None:
    for number in numbers:
        name = f"000_{number:05d}"
        output = out_dir / f"{name}.jsonl"
        if output.exists():
            print(f"{name}: done already", flush=True)
            continue
        if free_bytes() < MIN_FREE_BYTES:
            raise SystemExit(f"{name}: less than {MIN_FREE_BYTES // 10**9} GB free, stopped")
        for attempt in range(1, ATTEMPTS + 1):
            try:
                path = download(name)
                if extract(path) and output.exists():
                    break
                print(f"{name}: extraction failed (attempt {attempt})", flush=True)
            except OSError as error:
                print(f"{name}: download failed (attempt {attempt}): {error}", flush=True)
        else:
            raise SystemExit(f"{name}: failed {ATTEMPTS} times, stopped")
        path.unlink()
        print(f"{name}: finished", flush=True)


def _download(name: str) -> Path:
    # Imported here so the rest of the module works without the hub library.
    from huggingface_hub import hf_hub_download

    print(f"{name}: downloading", flush=True)
    return Path(
        hf_hub_download(
            REPOSITORY, f"data/vie_Latn/{name}.parquet", repo_type="dataset", local_dir=RAW, token=False
        )
    )


def _extract(path: Path) -> bool:
    # A separate process, so GPU memory is given back between files.
    return subprocess.run([sys.executable, "-I", "-X", "utf8", "-m", "envi.data.web", str(path)]).returncode == 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="envi.data.fetch", description=__doc__)
    parser.add_argument("first", type=int)
    parser.add_argument("last", type=int)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    numbers = list(range(args.first, args.last + 1))
    prepare(numbers, _download, _extract, OUT, lambda: shutil.disk_usage(OUT).free)


if __name__ == "__main__":
    main()
