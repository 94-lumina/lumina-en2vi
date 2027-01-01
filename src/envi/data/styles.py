"""The training set of the dialogue and style stage.

Usage: python -I -m envi.data.styles [--repeat 4] [--web-ratio 1]
Takes every synthetic line several times and a random share of the web lines of the public
dataset, and writes data/dataset/public-styles/. The base dataset is only read.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from envi.data import build as corpus
from envi.data.web import test_set_keys

WEB_SOURCE = "finetranslations"
SYNTHETIC = [Path("data/synthetic/deepseek-flash/scenes.jsonl"), Path("data/synthetic/stories/scenes.jsonl")]


def _web(path: Path, share: float, held: set[str], seed: int):
    """About `share` of the web records of a dataset file, read as neutral.

    The few web lines tagged by rule would teach that a tag means official boilerplate.
    """
    rng = random.Random(seed)
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if rng.random() >= share:
                continue
            record = json.loads(line)
            if record["source"] == WEB_SOURCE and corpus._pair_key(record) not in held:
                record["style"] = "neutral"
                yield record


def build_styles(
    synthetic: list[list[Path]], base_dir: Path, out_dir: Path, tier: str, exclude: set[str],
    repeat: int = 4, web_ratio: float = 1.0, valid_pairs: int = corpus.VALID_PAIRS, seed: int = 1,
    workers: int = 1,
) -> dict:
    """Write the fine-tuning set.

    Each synthetic corpus holds out its own validation scenes. The first one holds out the same
    scenes as the base dataset did, so the base model has not seen them. `web_ratio` is the number
    of web lines for each synthetic training line after repeating.
    """
    own = out_dir / "synthetic"
    corpus.build(synthetic, own, tier, exclude, valid_pairs, workers)
    lines = (own / "train.jsonl").read_text(encoding="utf-8").splitlines()
    held = [json.loads(line) for line in (own / "valid.jsonl").read_text(encoding="utf-8").splitlines()]
    held_keys = {corpus._pair_key(record) for record in held}

    sources, styles = Counter(), Counter()

    def count(record: dict, times: int = 1) -> None:
        sources[record["source"]] += times
        styles[record["style"]] += times

    web_total = json.loads((base_dir / "stats.json").read_text(encoding="utf-8"))["train_source"][WEB_SOURCE]
    share = min(web_ratio * repeat * len(lines) / web_total, 1.0)
    temporary = out_dir / "train.tmp"
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for line in lines:
            handle.write((line + "\n") * repeat)
            count(json.loads(line), repeat)
        for record in _web(base_dir / "train.jsonl", share, held_keys, seed):
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count(record)
    temporary.replace(out_dir / "train.jsonl")

    held += _web(base_dir / "valid.jsonl", 1.0, held_keys, seed)
    (out_dir / "valid.jsonl").write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in held), encoding="utf-8", newline="\n"
    )
    stats = {
        "tier": tier, "train": sum(sources.values()), "valid": len(held), "repeat": repeat, "web_ratio": web_ratio,
        "train_source": dict(sources), "train_style": dict(styles),
        "valid_source": dict(Counter(record["source"] for record in held)),
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=1) + "\n", encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(prog="envi.data.styles", description=__doc__)
    parser.add_argument("--repeat", type=int, default=4, help="times each synthetic line is used")
    parser.add_argument("--web-ratio", type=float, default=1.0, help="web lines per synthetic line used")
    args = parser.parse_args()

    base = Path("data/dataset/public")
    if missing := [path.as_posix() for path in [*SYNTHETIC, base / "train.jsonl"] if not path.exists()]:
        raise SystemExit(f"missing: {', '.join(missing)}")
    stats = build_styles(
        [[path] for path in SYNTHETIC], base, Path("data/dataset/public-styles"), "public",
        test_set_keys(Path("testsets")), args.repeat, args.web_ratio, workers=len(SYNTHETIC),
    )
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
