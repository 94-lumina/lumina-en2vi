"""Train the shared English and Vietnamese SentencePiece tokenizer.

Usage: python -I -m envi.data.tokenizer VOCAB_SIZE [VOCAB_SIZE ...]
Reads data/dataset/public/ and writes data/tokenizer/spm<size>.model and .vocab.

The model does no Unicode normalization: text goes through envi.data.normalize first, in
training and at inference alike.
"""

import argparse
import json
import random
from collections.abc import Iterable, Iterator
from pathlib import Path

import sentencepiece as spm

STYLES = ("neutral", "casual", "formal", "rough", "epic", "older_male", "younger_to_male")
# Reserved pieces. New styles take a spare, so the vocabulary never changes size.
SYMBOLS = (
    *(f"<{style}>" for style in STYLES),
    "<sep>",
    "<term>",
    *(f"<spare{i}>" for i in range(8)),
)
# Pairs read for training: all synthetic lines, and a random share of web lines up to this total.
SAMPLE_PAIRS = 1_000_000
SMALL_SOURCE = 100_000  # a source no bigger than this is used whole


def corpus(path: Path, pairs: int, sources: dict[str, int], small: int = SMALL_SOURCE) -> Iterator[str]:
    """Sentences to train on. `sources` holds the number of pairs of each source in the file."""
    whole = {source for source, count in sources.items() if count <= small}
    large = sum(count for source, count in sources.items() if source not in whole)
    wanted = max(pairs - sum(sources[source] for source in whole), 0)
    share = wanted / large if large else 0
    rng = random.Random(0)
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record["source"] in whole or rng.random() < share:
                yield record["en"]
                yield record["vi"]


def train(sentences: Iterable[str], vocab_size: int, prefix: Path) -> None:
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(sentences),
        model_prefix=str(prefix),
        vocab_size=vocab_size,
        model_type="unigram",
        byte_fallback=True,
        character_coverage=0.9999,
        normalization_rule_name="identity",
        user_defined_symbols=list(SYMBOLS),
        eos_id=0,
        unk_id=1,
        # Padding is Marian's extra last id, added when the model is built.
        pad_id=-1,
        bos_id=-1,
        # Small test corpora cannot fill the vocabulary.
        hard_vocab_limit=False,
        input_sentence_size=4 * SAMPLE_PAIRS,
        minloglevel=1,
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="envi.data.tokenizer", description=__doc__)
    parser.add_argument("sizes", nargs="+", type=int, metavar="VOCAB_SIZE")
    args = parser.parse_args()

    dataset = Path("data/dataset/public")
    stats = json.loads((dataset / "stats.json").read_text(encoding="utf-8"))
    sentences = list(corpus(dataset / "train.jsonl", SAMPLE_PAIRS, stats["train_source"]))
    print(f"{len(sentences)} sentences", flush=True)

    out_dir = Path("data/tokenizer")
    out_dir.mkdir(parents=True, exist_ok=True)
    for size in args.sizes:
        prefix = out_dir / f"spm{size}"
        train(sentences, size, prefix)
        model = spm.SentencePieceProcessor(model_file=f"{prefix}.model")
        print(f"{prefix}.model: {model.get_piece_size()} pieces", flush=True)


if __name__ == "__main__":
    main()
