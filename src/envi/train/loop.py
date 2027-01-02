"""The training loop: resumable, keeps the checkpoint with the best chrF, and remembers which
data tiers a model has seen.
"""

import json
import os
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import sacrebleu
import sentencepiece as spm
import torch
from torch.nn import functional as F

from envi import inputs
from envi.train import data, model


@dataclass(frozen=True)
class Config:
    size: model.Size
    tier: str = "public"
    seed: int = 1
    batch_tokens: int = 4000  # padded source plus target tokens in one forward pass
    accumulate: int = 4  # forward passes per optimizer step
    lr: float = 1e-3  # peak, reached at the end of warmup
    warmup: int = 4000
    smoothing: float = 0.1
    save_every: int = 1000  # also how often validation runs
    log_every: int = 100
    chrf_lines: int = 500  # validation lines translated to measure chrF
    patience: int = 0  # stop after this many measurements without a better chrF; 0: never
    neutral_styles: bool = False  # read every line as neutral, for stages that do not teach styles


def learning_rate(step: int, peak: float, warmup: int) -> float:
    return peak * min(step / warmup, (warmup / step) ** 0.5)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _autocast(device: torch.device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()


def _loss(net, source, mask, target, smoothing: float) -> tuple[torch.Tensor, int]:
    """Summed loss over the target tokens of a batch, and their number."""
    pad = net.config.pad_token_id
    decoder = torch.cat([torch.full_like(target[:, :1], pad), target[:, :-1]], dim=1)
    hidden = net.model(input_ids=source, attention_mask=mask, decoder_input_ids=decoder, use_cache=False)
    real = target != pad
    # Project only real positions; padding would waste memory.
    logits = net.lm_head(hidden.last_hidden_state[real])
    loss = F.cross_entropy(logits.float(), target[real], reduction="sum", label_smoothing=smoothing)
    return loss, int(real.sum())


@torch.no_grad()
def validation_loss(net, examples, sp, config: Config) -> float:
    device = next(net.parameters()).device
    total, tokens = 0.0, 0
    net.eval()
    for batch in data.plan(examples, sp, 0, config.seed, config.batch_tokens, drop=0):
        parts = [t.to(device) for t in data.collate(examples, sp, batch, net.config.pad_token_id, config.neutral_styles)]
        with _autocast(device):
            loss, count = _loss(net, *parts, smoothing=0)
        total += loss.item()
        tokens += count
    net.train()
    return total / tokens


@torch.no_grad()
def greedy(net, sources: list[list[int]], sp: spm.SentencePieceProcessor, limit: int = 256) -> list[list[int]]:
    """Translations as ids, without the end piece. One line at a time, so nothing is padded."""
    device = next(net.parameters()).device
    pad, eos = net.config.pad_token_id, sp.eos_id()
    outputs = []
    for source in sources:
        input_ids = torch.tensor([source], device=device)
        encoded = net.model.encoder(input_ids=input_ids)
        produced = [pad]
        while len(produced) <= limit:
            decoder = torch.tensor([produced], device=device)
            hidden = net.model.decoder(
                input_ids=decoder, encoder_hidden_states=encoded.last_hidden_state, use_cache=False
            ).last_hidden_state
            logits = net.lm_head(hidden[0, -1])
            logits[pad] = -torch.inf
            best = int(logits.argmax())
            if best == eos:
                break
            produced.append(best)
        outputs.append(produced[1:])
    return outputs


@torch.no_grad()
def translate(
    net, sources: list[list[int]], sp: spm.SentencePieceProcessor, batch: int = 32, limit: int = 256
) -> list[list[int]]:
    """Like greedy(), many lines at a time."""
    device = next(net.parameters()).device
    pad, eos = net.config.pad_token_id, sp.eos_id()
    order = sorted(range(len(sources)), key=lambda i: len(sources[i]))
    outputs: list[list[int]] = [[] for _ in sources]
    for start in range(0, len(order), batch):
        chosen = order[start : start + batch]
        input_ids = data.pad_rows([sources[i] for i in chosen], pad).to(device)
        produced = net.generate(
            input_ids=input_ids, attention_mask=(input_ids != pad).long(), max_new_tokens=limit, num_beams=1,
            do_sample=False, decoder_start_token_id=pad, pad_token_id=pad, eos_token_id=eos,
            suppress_tokens=[pad],
        )
        for number, row in zip(chosen, produced.tolist()):
            row = row[1:]
            outputs[number] = row[: row.index(eos)] if eos in row else row
    return outputs


def validation_chrf(net, examples, sp, config: Config) -> float:
    """chrF of the model's translations of a fixed sample of the validation lines."""
    chosen = np.random.default_rng(config.seed).permutation(len(examples))[: config.chrf_lines]
    sources, references = [], []
    for number in sorted(chosen.tolist()):
        example = examples[number]
        previous = [line.tolist() for line in example.previous]
        style = "neutral" if config.neutral_styles else example.style
        hints = [int(i) for i in example.hints]
        sources.append(inputs.assemble(sp, style, previous, example.current.tolist(), hints=hints))
        references.append(sp.decode(example.target.tolist()))
    device = next(net.parameters()).device
    net.eval()
    with _autocast(device):
        outputs = translate(net, sources, sp)
    net.train()
    return sacrebleu.corpus_chrf([sp.decode(ids) for ids in outputs], [references]).score


def weights_file(path: Path) -> Path:
    """A checkpoint file, or the best one of a run folder."""
    if path.is_dir():
        best = path / "best.pt"
        return best if best.exists() else path / "checkpoint.pt"
    return path


def _inherit(tiers: list[str], tier: str) -> set[str]:
    if tier == "public" and "personal" in tiers:
        raise ValueError("a public run cannot continue a checkpoint trained on personal-tier data")
    return set(tiers)


def _save(path: Path, state: dict) -> None:
    # Written aside and renamed, so a stop while saving cannot lose the last checkpoint.
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def _log(path: Path, entry: dict) -> None:
    print(json.dumps(entry), flush=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(entry) + "\n")


def train(
    examples: list[data.Example],
    sp: spm.SentencePieceProcessor,
    config: Config,
    run_dir: Path,
    steps: int,
    valid: list[data.Example] | None = None,
    init_from: Path | None = None,
    hours: float | None = None,
):
    """Train until `steps` optimizer steps, continuing from run_dir if it holds a checkpoint.

    With `hours`, this call stops after that long and saves, to be continued later.
    A new run may start from the weights of another one (`init_from`: its folder or a file).
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = run_dir / "checkpoint.pt"
    device = _device()
    torch.manual_seed(config.seed)
    vocab_size = sp.get_piece_size() + 1
    net = model.build(config.size, vocab_size).to(device)
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=config.lr, betas=(0.9, 0.98), eps=1e-9, weight_decay=0.01,
        # One kernel for all weights; ten times quicker than one operation for each.
        fused=device.type == "cuda",
    )
    step, epoch, position, tiers = 0, 0, 0, set()
    best, stale = -1.0, 0

    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        tiers = _inherit(state["tiers"], config.tier)
        best, stale = state.get("best", -1.0), state.get("stale", 0)
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step, epoch, position = state["step"], state["epoch"], state["position"]
        torch.set_rng_state(state["rng"])
        if device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"])
    elif init_from:
        state = torch.load(weights_file(init_from), map_location="cpu", weights_only=True)
        tiers = _inherit(state["tiers"], config.tier)
        if (state["size"], state["vocab_size"]) != (asdict(config.size), vocab_size):
            raise ValueError(f"{init_from} holds a model of another size or vocabulary")
        net.load_state_dict(state["model"])
    tiers.add(config.tier)

    def save() -> None:
        _save(
            checkpoint,
            {
                "model": net.state_dict(), "optimizer": optimizer.state_dict(), "step": step, "epoch": epoch,
                "position": position, "tiers": sorted(tiers), "size": asdict(config.size),
                "best": best, "stale": stale,
                "vocab_size": vocab_size, "seed": config.seed, "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None,
            },
        )

    net.train()
    batches = data.plan(examples, sp, epoch, config.seed, config.batch_tokens)
    seen_loss, seen_tokens, started = 0.0, 0, time.perf_counter()
    deadline = None if hours is None else started + hours * 3600
    while step < steps and not (config.patience and stale >= config.patience):
        optimizer.zero_grad(set_to_none=True)
        step_tokens = 0
        for _ in range(config.accumulate):
            if position >= len(batches):
                epoch, position = epoch + 1, 0
                batches = data.plan(examples, sp, epoch, config.seed, config.batch_tokens)
            parts = data.collate(examples, sp, batches[position], vocab_size - 1, config.neutral_styles)
            position += 1
            with _autocast(device):
                loss, count = _loss(net, *(t.to(device) for t in parts), smoothing=config.smoothing)
            loss.backward()
            seen_loss += loss.item()
            step_tokens += count
        step += 1
        seen_tokens += step_tokens
        for parameter in net.parameters():
            if parameter.grad is not None:
                parameter.grad /= step_tokens
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, config.lr, config.warmup)
        optimizer.step()
        model.zero_padding(net)

        if step % config.log_every == 0:
            elapsed = time.perf_counter() - started
            _log(run_dir / "log.jsonl", {
                "step": step, "epoch": epoch, "loss": round(seen_loss / seen_tokens, 4),
                "lr": learning_rate(step, config.lr, config.warmup),
                "target_tokens_per_second": round(seen_tokens / elapsed),
            })
            seen_loss, seen_tokens, started = 0.0, 0, time.perf_counter()
        if step % config.save_every == 0 or step == steps:
            if valid:
                loss_now = validation_loss(net, valid, sp, config)
                chrf = validation_chrf(net, valid, sp, config)
                _log(run_dir / "log.jsonl", {"step": step, "valid_loss": round(loss_now, 4), "valid_chrf": round(chrf, 2)})
                if chrf > best:
                    best, stale = chrf, 0
                    _save(run_dir / "best.pt", {
                        "model": net.state_dict(), "step": step, "chrf": chrf, "tiers": sorted(tiers),
                        "size": asdict(config.size), "vocab_size": vocab_size,
                    })
                else:
                    stale += 1
            save()
        if deadline is not None and time.perf_counter() >= deadline:
            if step % config.save_every and step < steps:
                save()
            print(f"time limit reached at step {step} of {steps}; run the same command to continue", flush=True)
            break
    return net
