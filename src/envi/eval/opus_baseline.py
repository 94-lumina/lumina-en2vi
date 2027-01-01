"""OPUS-MT English to Vietnamese baseline, run as int8 CTranslate2 on CPU.

Usage: python -m envi.eval.opus_baseline [--beam N] [--threads N]
"""

import argparse
import json
from pathlib import Path

import ctranslate2
from transformers import AutoTokenizer

from envi.eval import runner

SOURCE_DIR = Path("data/models/opus-mt-en-vi")
CT2_DIR = Path("data/models/opus-mt-en-vi-int8")
# The model is multi-target and needs the target language as the first token.
TARGET_TOKEN = ">>vie<<"
MAX_LENGTH = 256


def load_translator(beam: int, threads: int):
    if not CT2_DIR.exists():
        converter = ctranslate2.converters.TransformersConverter(str(SOURCE_DIR))
        converter.convert(str(CT2_DIR), quantization="int8")
    tokenizer = AutoTokenizer.from_pretrained(SOURCE_DIR)
    translator = ctranslate2.Translator(str(CT2_DIR), device="cpu", compute_type="int8", intra_threads=threads)

    def translate(text: str) -> str:
        tokens = tokenizer.convert_ids_to_tokens(tokenizer.encode(f"{TARGET_TOKEN} {text}"))
        result = translator.translate_batch([tokens], beam_size=beam, max_decoding_length=MAX_LENGTH)
        ids = tokenizer.convert_tokens_to_ids(result[0].hypotheses[0])
        return tokenizer.decode(ids, skip_special_tokens=True)

    return translate


def main() -> None:
    parser = argparse.ArgumentParser(prog="envi.eval.opus_baseline", description=__doc__)
    parser.add_argument("--beam", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    translate = load_translator(args.beam, args.threads)
    translate("Warm up.")
    out_dir = Path(f"runs/baselines/opus-mt-beam{args.beam}")
    summary = runner.run(translate, Path("testsets"), out_dir)
    size = sum(f.stat().st_size for f in CT2_DIR.rglob("*") if f.is_file())
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"model size: {size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
