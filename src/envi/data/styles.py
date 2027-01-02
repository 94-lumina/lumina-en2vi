"""The training set of the dialogue and style stage.

Usage: python -I -m envi.data.styles [--repeat 4] [--web-ratio 1] [--augment 0.2] [--hints 0.05]
Takes every synthetic and translated line several times and a random share of the web lines of the public
dataset, and writes data/dataset/public-styles/. The base dataset is only read.
A share of the training lines is written with other casing or without the final period, and a
share carries term hints (see hints.py).
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from envi.data import build as corpus
from envi.data import hints
from envi.data.web import test_set_keys

WEB_SOURCE = "finetranslations"
TRANSLATED = Path("data/synthetic/translated/lines.jsonl")
NAME_WORDS = 3  # lines this short are also seen capitalised, like item and class names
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


def augment(record: dict, rng: random.Random) -> dict:
    """The record in another written form of the same line, or unchanged if it has none.

    Lower case covers the context too, as speech recognition would. A dropped final period is
    dropped on both sides, so the model does not learn to add one.
    """
    en, vi = record["en"], record["vi"]
    variants = []
    if en != en.lower():
        variants.append({"en": en.lower(), "prev": [line.lower() for line in record.get("prev", [])]})
    if en.endswith(".") and not en.endswith("..") and vi.endswith(".") and not vi.endswith(".."):
        variants.append({"en": en[:-1], "vi": vi[:-1]})
    words = en.split()
    if len(words) <= NAME_WORDS:
        named = " ".join(word[:1].upper() + word[1:] for word in words)
        if named != en:
            variants.append({"en": named})
    return {**record, **rng.choice(variants)} if variants else record


def build_styles(
    synthetic: list[list[Path]], base_dir: Path, out_dir: Path, tier: str, exclude: set[str],
    repeat: int = 4, web_ratio: float = 1.0, valid_pairs: int = corpus.VALID_PAIRS, seed: int = 1,
    workers: int = 1, augment_share: float = 0.0, extra: list[Path] = (),
    hint_share: float = 0.0, held_terms: set[str] = frozenset(),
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
    translated: list[str] = []
    if extra:
        # Lines collected one by one to fill gaps: a validation share would take them all.
        added = out_dir / "extra"
        corpus.build([list(extra)], added, tier, exclude, 0, workers)
        translated = (added / "train.jsonl").read_text(encoding="utf-8").splitlines()
        lines += translated

    sources, styles = Counter(), Counter()

    def count(record: dict, times: int = 1) -> None:
        sources[record["source"]] += times
        styles[record["style"]] += times

    web_total = json.loads((base_dir / "stats.json").read_text(encoding="utf-8"))["train_source"][WEB_SOURCE]
    share = min(web_ratio * repeat * len(lines) / web_total, 1.0)
    rng = random.Random(seed)

    def write(handle, record: dict) -> None:
        if rng.random() < augment_share:
            record = augment(record, rng)
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    pool, hint_chance, hinted = None, 0.0, 0
    hint_rng = random.Random(seed + 1)
    if hint_share:
        pool = hints.Pool.build(map(json.loads, translated), map(json.loads, lines), held_terms)
        candidates = sum(bool(hints.slots(json.loads(line), pool)) for line in lines)
        # Only synthetic lines are hinted; the share counts the web lines beside them too.
        wanted = hint_share * len(lines) * (1 + web_ratio)
        hint_chance = min(wanted / candidates, 1.0) if candidates else 0.0

    temporary = out_dir / "train.tmp"
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for line in lines:
            record = json.loads(line)
            for _ in range(repeat):
                made = None
                if hint_rng.random() < hint_chance:
                    made = hints.add(record, pool, hint_rng)
                hinted += made is not None
                write(handle, made or record)
            count(record, repeat)
        for record in _web(base_dir / "train.jsonl", share, held_keys, seed):
            write(handle, record)
            count(record)
    temporary.replace(out_dir / "train.jsonl")

    held += _web(base_dir / "valid.jsonl", 1.0, held_keys, seed)
    (out_dir / "valid.jsonl").write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in held), encoding="utf-8", newline="\n"
    )
    stats = {
        "tier": tier, "train": sum(sources.values()), "valid": len(held), "repeat": repeat, "web_ratio": web_ratio, "augment": augment_share,
        "hinted": hinted,
        "train_source": dict(sources), "train_style": dict(styles),
        "valid_source": dict(Counter(record["source"] for record in held)),
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=1) + "\n", encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(prog="envi.data.styles", description=__doc__)
    parser.add_argument("--repeat", type=int, default=4, help="times each synthetic line is used")
    parser.add_argument("--web-ratio", type=float, default=1.0, help="web lines per synthetic line used")
    parser.add_argument("--augment", type=float, default=0.2, help="share of training lines written another way")
    parser.add_argument("--hints", type=float, default=0.05, help="share of training lines with term hints")
    args = parser.parse_args()

    base = Path("data/dataset/public")
    extra = [TRANSLATED] if TRANSLATED.exists() else []
    if missing := [path.as_posix() for path in [*SYNTHETIC, base / "train.jsonl"] if not path.exists()]:
        raise SystemExit(f"missing: {', '.join(missing)}")
    stats = build_styles(
        [[path] for path in SYNTHETIC], base, Path("data/dataset/public-styles"), "public",
        test_set_keys(Path("testsets")), args.repeat, args.web_ratio, workers=len(SYNTHETIC),
        augment_share=args.augment, extra=extra,
        hint_share=args.hints, held_terms=hints.held_terms(Path("testsets")),
    )
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
