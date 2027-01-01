"""Start or continue a training run.

Usage: python -I -m envi.train.run RUN_NAME --size tiny --pairs 500000 --epochs 8
       python -I -m envi.train.run RUN_NAME          continue it with the same settings
Reads data/dataset/<tier>/ (or --data) and data/tokenizer/, writes runs/<tier>/<name>/. A run continues from
its last checkpoint and remembers its settings; an argument given again replaces the saved one.
"""

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import sentencepiece as spm

from envi.train import cache, data, loop, model


def start(
    run_dir: Path,
    dataset: Path,
    tokenizer: Path,
    config: loop.Config,
    pairs: int | None = None,
    epochs: float | None = None,
    steps: int | None = None,
    init_from: Path | None = None,
    hours: float | None = None,
    options: dict | None = None,
) -> None:
    sp = spm.SentencePieceProcessor(model_file=str(tokenizer))
    stats = json.loads((dataset / "stats.json").read_text(encoding="utf-8"))
    if pairs is None:
        examples = cache.open_dataset(dataset, tokenizer, config.tier)
    else:
        examples = data.load(dataset / "train.jsonl", sp, config.tier, pairs, stats["train_source"])
    valid = data.load(dataset / "valid.jsonl", sp, config.tier)
    if steps is None:
        batches = len(data.plan(examples, sp, 0, config.seed, config.batch_tokens))
        steps = math.floor(batches * epochs / config.accumulate)

    run_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "tokenizer": str(tokenizer), "data": stats, "pairs": len(examples), "valid_pairs": len(valid),
        "steps": steps, "config": asdict(config), "init_from": str(init_from) if init_from else None,
        "options": options,
    }
    (run_dir / "run.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(f"{len(examples)} training pairs, {len(valid)} validation pairs, {steps} steps", flush=True)
    loop.train(examples, sp, config, run_dir, steps, valid, init_from, hours)


TRAINING = ("batch_tokens", "accumulate", "lr", "warmup", "save_every", "chrf_lines", "patience", "neutral_styles")


def main(argv: list[str] | None = None) -> None:
    # Only what was typed appears in the result, so that it can be told from what was saved.
    parser = argparse.ArgumentParser(prog="envi.train.run", description=__doc__, argument_default=argparse.SUPPRESS)
    parser.add_argument("name")
    parser.add_argument("--size", choices=list(model.SIZES))
    parser.add_argument("--tier", choices=["public", "personal"], default="public")
    parser.add_argument("--pairs", type=int, help="train on about this many pairs instead of all")
    length = parser.add_mutually_exclusive_group()
    length.add_argument("--epochs", type=float)
    length.add_argument("--steps", type=int)
    for field in TRAINING[:-1]:
        parser.add_argument(f"--{field.replace('_', '-')}", type=type(getattr(loop.Config, field)))
    parser.add_argument("--neutral-styles", action=argparse.BooleanOptionalAction, help="read every line as neutral")
    parser.add_argument("--data", help="folder under data/dataset/ to read instead of the tier's own")
    parser.add_argument("--init-from", help="start a new run from the weights of this one")
    parser.add_argument("--hours", type=float, help="save and stop after this long; run again to continue")
    given = vars(parser.parse_args(argv))
    name, tier, hours = given.pop("name"), given.pop("tier"), given.pop("hours", None)

    run_dir = Path("runs") / tier / name
    record = run_dir / "run.json"
    saved = (json.loads(record.read_text(encoding="utf-8")).get("options") if record.exists() else None) or {}
    # The length of a run is one setting written two ways.
    if "epochs" in given or "steps" in given:
        saved = {key: value for key, value in saved.items() if key not in ("epochs", "steps")}
    options = {**saved, **given}
    if "size" not in options or not ("epochs" in options or "steps" in options):
        parser.error(f"{name} has no saved settings yet: give --size and --epochs (or --steps) once")

    config = loop.Config(
        size=model.SIZES[options["size"]], tier=tier,
        **{field: options[field] for field in TRAINING if field in options},
    )
    init_from = options.get("init_from")
    start(
        run_dir,
        Path("data/dataset") / options.get("data", tier),
        Path("data/tokenizer") / f"spm{cache.VOCAB[options['size']]}.model",
        config, options.get("pairs"), options.get("epochs"), options.get("steps"),
        Path(init_from) if init_from else None, hours, options,
    )


if __name__ == "__main__":
    main()
