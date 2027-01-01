"""Convert a trained model to CTranslate2.

Usage: python -I -m envi.export RUN_DIR [--quantization int8]
Takes the best checkpoint of the run and writes RUN_DIR/ct2/. Release builds need a further check of the checkpoint's data tiers.
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import sentencepiece as spm
import torch
from ctranslate2.converters import TransformersConverter

from envi.inputs import TOKENIZER_FILE
from envi.train import loop, model


def export(net, sp_path: Path, out_dir: Path, quantization: str | None = "int8") -> None:
    sp = spm.SentencePieceProcessor(model_file=str(sp_path))
    vocab = {sp.id_to_piece(i): i for i in range(sp.get_piece_size())}
    vocab["<pad>"] = len(vocab)
    # The converter reads a saved Hugging Face model with its Marian tokenizer.
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        net.save_pretrained(folder)
        (folder / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
        for name in ("source.spm", "target.spm"):
            shutil.copyfile(sp_path, folder / name)
        (folder / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "MarianTokenizer"}), encoding="utf-8")
        TransformersConverter(str(folder)).convert(str(out_dir), quantization=quantization, force=True)
    shutil.copyfile(sp_path, Path(out_dir) / TOKENIZER_FILE)


def load_checkpoint(path: Path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    net = model.build(model.Size(**state["size"]), state["vocab_size"])
    net.load_state_dict(state["model"])
    return net.eval()


def main() -> None:
    parser = argparse.ArgumentParser(prog="envi.export", description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--quantization", default="int8")
    args = parser.parse_args()

    record = json.loads((args.run_dir / "run.json").read_text(encoding="utf-8"))
    export(load_checkpoint(loop.weights_file(args.run_dir)), Path(record["tokenizer"]), args.run_dir / "ct2", args.quantization)
    print(args.run_dir / "ct2")


if __name__ == "__main__":
    main()
