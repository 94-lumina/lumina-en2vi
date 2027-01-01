"""Translate the test sets with a large teacher model in 4-bit on the GPU.

Usage: python -m envi.eval.teacher NAME [--batch N]
NAME is a folder under data/models/.
"""

import argparse
import json
import os
import time
from pathlib import Path

# Models are read from disk only: never fetch files or remote code while evaluating.
os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

from envi.eval import prompts, runner
from envi.markup import parse_glossary

MAX_NEW_TOKENS = 128
# A ten-line scene with its JSON wrapping needs far more than one line.
CHAT_MAX_NEW_TOKENS = 1024


def load_model(model_dir: Path):
    tokenizer = AutoTokenizer.from_pretrained(model_dir, padding_side="left")
    quantization = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
    )
    model = AutoModelForImageTextToText.from_pretrained(
        model_dir, quantization_config=quantization, device_map={"": 0}, use_kernels=False
    ).eval()
    return tokenizer, model


def load_chat(model_dir: Path):
    """A chat(messages, sample) function: sampled for writing, greedy for translating."""
    tokenizer, model = load_model(model_dir)

    def chat(messages: list[dict[str, str]], sample: bool) -> str:
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)
        sampling = {"do_sample": True, "temperature": 0.9, "top_p": 0.95} if sample else {"do_sample": False}
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=CHAT_MAX_NEW_TOKENS, **sampling)
        return tokenizer.decode(generated[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)

    return chat


def load_translator(model_dir: Path, batch: int):
    tokenizer, model = load_model(model_dir)

    def translate_set(rows: list[dict]) -> list[str]:
        texts = [
            tokenizer.apply_chat_template(
                prompts.build_messages(
                    row["english"],
                    row["style"],
                    context,
                    parse_glossary(row["glossary"]) if row.get("glossary") else [],
                ),
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for row, context in zip(rows, prompts.contexts(rows))
        ]
        outputs = []
        for start in range(0, len(texts), batch):
            inputs = tokenizer(
                texts[start : start + batch], return_tensors="pt", padding=True, add_special_tokens=False
            ).to(model.device)
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
            new_tokens = generated[:, inputs["input_ids"].shape[1] :]
            outputs += [prompts.clean_output(t) for t in tokenizer.batch_decode(new_tokens, skip_special_tokens=True)]
        return outputs

    return translate_set


def main() -> None:
    parser = argparse.ArgumentParser(prog="envi.eval.teacher", description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()

    translate_set = load_translator(Path("data/models") / args.name, args.batch)
    start = time.perf_counter()
    summary = runner.evaluate(translate_set, Path("testsets"), Path("runs/baselines") / args.name)
    lines = sum(s["lines"] for s in summary["sets"].values())
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"speed: {lines / (time.perf_counter() - start):.1f} lines/s")


if __name__ == "__main__":
    main()
