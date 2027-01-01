"""LaBSE sentence embeddings, read from a local folder (no remote code, no downloads)."""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

MAX_TOKENS = 128
BATCH = 256


class Labse:
    """Callable as embed(texts). Vectors are cached until clear(), so work can be batched."""

    def __init__(self, folder: Path, device: str = "cuda"):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.model = AutoModel.from_pretrained(folder, local_files_only=True, dtype=torch.float16)
        self.model.eval().to(device)
        # The sentence vector is the first token passed through one extra layer with tanh.
        settings = json.loads((folder / "2_Dense" / "config.json").read_text(encoding="utf-8"))
        weights = load_file(folder / "2_Dense" / "model.safetensors")
        self.dense = torch.nn.Linear(settings["in_features"], settings["out_features"])
        self.dense.load_state_dict({"weight": weights["linear.weight"], "bias": weights["linear.bias"]})
        self.dense.to(device, torch.float16)
        self.cache: dict[str, torch.Tensor] = {}

    def warm(self, texts: list[str]) -> None:
        # Similar lengths together, so little time goes into padding.
        todo = sorted({t for t in texts if t not in self.cache}, key=len)
        for start in range(0, len(todo), BATCH):
            batch = todo[start : start + BATCH]
            inputs = self.tokenizer(
                batch, padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt"
            ).to(self.device)
            with torch.inference_mode():
                first = self.model(**inputs).last_hidden_state[:, 0]
                vectors = torch.nn.functional.normalize(torch.tanh(self.dense(first)).float(), dim=1).cpu()
            self.cache.update(zip(batch, vectors))

    def __call__(self, texts: list[str]) -> torch.Tensor:
        self.warm(texts)
        return torch.stack([self.cache[t] for t in texts])

    def clear(self) -> None:
        self.cache.clear()
