"""Choosing the best checkpoint by chrF, stopping, and starting from another run."""

import json
from dataclasses import replace

import pytest
import torch

from envi import export, inputs
from envi.data.tokenizer import STYLES
from envi.train import data, loop, model

MICRO = model.Size(encoder_layers=2, decoder_layers=2, width=128, feed_forward=256, heads=4)
CONFIG = loop.Config(size=MICRO, batch_tokens=400, accumulate=1, lr=3e-3, warmup=50, save_every=50, chrf_lines=20)


@pytest.fixture(scope="module")
def examples(sp, toy_pairs, tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "train.jsonl"
    path.write_text(
        "".join(
            json.dumps({"en": en, "vi": vi, "style": "neutral", "source": "s", "tier": "public", "prev": []}) + "\n"
            for en, vi in toy_pairs
        ),
        encoding="utf-8",
    )
    return data.load(path, sp, "public")


def entries(run_dir):
    text = (run_dir / "log.jsonl").read_text(encoding="utf-8")
    return [e for e in map(json.loads, text.splitlines()) if "valid_chrf" in e]


def same_weights(a, b):
    return all(torch.equal(x.cpu(), y.cpu()) for x, y in zip(a.parameters(), b.parameters()))


def test_batched_translation_equals_one_line_at_a_time(sp, examples, toy_pairs, tmp_path):
    net = loop.train(examples, sp, CONFIG, tmp_path, steps=150).eval()
    sources = [inputs.encode_source(sp, en) for en, _ in toy_pairs[::9]]
    sources.append(inputs.encode_source(sp, "I see the gate.", previous=["We want a sword.", "You find the king."]))
    assert loop.translate(net, sources, sp, batch=5) == loop.greedy(net, sources, sp)


def test_the_best_checkpoint_is_the_one_with_the_highest_chrf(sp, examples, tmp_path):
    loop.train(examples, sp, CONFIG, tmp_path, steps=200, valid=examples)
    log = entries(tmp_path)
    assert [e["step"] for e in log] == [50, 100, 150, 200]
    best = max(log, key=lambda e: e["valid_chrf"])
    assert best["valid_chrf"] > log[0]["valid_chrf"]
    state = torch.load(tmp_path / "best.pt", weights_only=True)
    assert state["step"] == best["step"]
    assert export.load_checkpoint(tmp_path / "best.pt").config.vocab_size == state["vocab_size"]


def test_training_stops_when_chrf_stops_improving(sp, examples, tmp_path):
    config = replace(CONFIG, lr=0.0, save_every=2, patience=2)
    loop.train(examples, sp, config, tmp_path, steps=4, valid=examples)
    loop.train(examples, sp, config, tmp_path, steps=20, valid=examples)
    assert [e["step"] for e in entries(tmp_path)] == [2, 4, 6]
    loop.train(examples, sp, config, tmp_path, steps=20, valid=examples)
    assert torch.load(tmp_path / "checkpoint.pt", weights_only=True)["step"] == 6


def test_a_time_limit_saves_the_checkpoint_and_the_next_run_goes_on(sp, examples, tmp_path):
    straight = loop.train(examples, sp, CONFIG, tmp_path / "straight", steps=4)
    loop.train(examples, sp, CONFIG, tmp_path / "parts", steps=4, hours=1e-9)
    assert torch.load(tmp_path / "parts" / "checkpoint.pt", weights_only=True)["step"] == 1
    resumed = loop.train(examples, sp, CONFIG, tmp_path / "parts", steps=4)
    assert all(
        torch.allclose(x.cpu(), y.cpu(), atol=1e-4) for x, y in zip(straight.parameters(), resumed.parameters())
    )


def test_neutral_styles_train_and_validate_as_if_every_line_were_neutral(sp, examples, tmp_path):
    index = examples.index.copy()
    index[:, data.STYLE] = STYLES.index("epic")
    tagged = data.Dataset(examples.tokens, index)
    ignoring = replace(CONFIG, neutral_styles=True)

    plain = loop.train(examples, sp, CONFIG, tmp_path / "plain", steps=4)
    neutral = loop.train(tagged, sp, ignoring, tmp_path / "neutral", steps=4)
    assert all(torch.allclose(x.cpu(), y.cpu(), atol=1e-4) for x, y in zip(plain.parameters(), neutral.parameters()))
    assert loop.validation_loss(plain, tagged, sp, ignoring) == loop.validation_loss(plain, examples, sp, CONFIG)
    assert loop.validation_loss(plain, tagged, sp, CONFIG) != loop.validation_loss(plain, examples, sp, CONFIG)
    seen = []
    translate = loop.translate
    try:
        loop.translate = lambda net, sources, *args, **kwargs: seen.extend(sources) or translate(net, sources, *args, **kwargs)
        loop.validation_chrf(plain, tagged, sp, ignoring)
    finally:
        loop.translate = translate
    assert {source[0] for source in seen} == {inputs.encode_source(sp, "x")[0]}


def test_a_run_can_start_from_another_runs_weights(sp, examples, tmp_path):
    first = loop.train(examples, sp, CONFIG, tmp_path / "first", steps=3)
    second = loop.train(examples, sp, CONFIG, tmp_path / "second", steps=0, init_from=tmp_path / "first")
    assert same_weights(first, second)
    # Once the run has a checkpoint of its own, that one counts.
    trained = loop.train(examples, sp, CONFIG, tmp_path / "second", steps=2, init_from=tmp_path / "first")
    again = loop.train(examples, sp, CONFIG, tmp_path / "second", steps=2, init_from=tmp_path / "first")
    assert same_weights(trained, again) and not same_weights(first, again)


def test_personal_data_is_inherited_through_the_starting_weights(sp, examples, tmp_path):
    loop.train(examples, sp, replace(CONFIG, tier="personal"), tmp_path / "personal", steps=1)
    with pytest.raises(ValueError, match="personal"):
        loop.train(examples, sp, CONFIG, tmp_path / "public", steps=1, init_from=tmp_path / "personal")


def test_starting_weights_must_fit_the_model(sp, examples, tmp_path):
    loop.train(examples, sp, CONFIG, tmp_path / "first", steps=1)
    other = replace(CONFIG, size=model.Size(1, 1, 64, 128, 2))
    with pytest.raises(ValueError, match="size"):
        loop.train(examples, sp, other, tmp_path / "second", steps=1, init_from=tmp_path / "first")
