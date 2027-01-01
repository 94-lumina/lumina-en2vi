import json
from dataclasses import replace

import pytest
import torch

from envi import inputs
from envi.train import data, loop, model

MICRO = model.Size(encoder_layers=2, decoder_layers=2, width=128, feed_forward=256, heads=4)
CONFIG = loop.Config(size=MICRO, batch_tokens=400, accumulate=1, lr=3e-3, warmup=50, save_every=1000)


def write(path, pairs, source="deepseek-flash", tier="public", prev=()):
    records = [
        {"en": en, "vi": vi, "style": "neutral", "source": source, "tier": tier, "prev": list(prev)}
        for en, vi in pairs
    ]
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def examples(sp, toy_pairs, tmp_path_factory):
    path = write(tmp_path_factory.mktemp("data") / "train.jsonl", toy_pairs, prev=["We."])
    return data.load(path, sp, "public")


@pytest.mark.parametrize("size, vocab, low, high", [("tiny", 16001, 9e6, 11e6), ("full", 32001, 80e6, 92e6)])
def test_model_sizes(size, vocab, low, high):
    with torch.device("meta"):
        built = model.build(model.SIZES[size], vocab)
    assert low <= sum(p.numel() for p in built.parameters()) <= high


def test_padding_row_starts_and_stays_at_zero(sp, examples, tmp_path):
    trained = loop.train(examples, sp, CONFIG, tmp_path, steps=3)
    weight = trained.model.shared.weight
    assert weight[sp.get_piece_size()].abs().sum() == 0
    assert trained.lm_head.weight is weight


def test_load_keeps_lines_and_context(sp, examples, toy_pairs):
    first = examples[0]
    assert list(first.current) == sp.encode(toy_pairs[0][0])
    assert [list(p) for p in first.previous] == [sp.encode("We.")]
    assert list(first.target) == inputs.encode_target(sp, toy_pairs[0][1])


def test_public_run_rejects_personal_records(sp, toy_pairs, tmp_path):
    path = write(tmp_path / "train.jsonl", toy_pairs[:3], tier="personal")
    with pytest.raises(ValueError, match="personal"):
        data.load(path, sp, "public")
    assert len(data.load(path, sp, "personal")) == 3


def test_every_example_is_in_one_batch_within_the_token_budget(sp, examples):
    batches = data.plan(examples, sp, epoch=0, seed=1, max_tokens=300)
    assert sorted(i for batch in batches for i, _ in batch) == list(range(len(examples)))
    for batch in batches:
        source, mask, target = data.collate(examples, sp, batch, pad=400)
        assert source.numel() + target.numel() <= 300
        assert mask.sum() == (source != 400).sum()


def test_batches_repeat_for_the_same_epoch_and_change_with_it(sp, examples):
    assert list(data.plan(examples, sp, 0, 1, 300)) == list(data.plan(examples, sp, 0, 1, 300))
    assert list(data.plan(examples, sp, 0, 1, 300)) != list(data.plan(examples, sp, 1, 1, 300))


def test_context_is_dropped_about_half_the_time(sp, examples):
    kept = [keep for epoch in range(10) for batch in data.plan(examples, sp, epoch, 1, 300) for _, keep in batch]
    assert 0.4 < sum(kept) / len(kept) < 0.6


def test_model_overfits_a_hundred_pairs(sp, examples, toy_pairs, tmp_path):
    trained = loop.train(examples, sp, CONFIG, tmp_path, steps=500).eval()
    outputs = loop.greedy(trained, [inputs.encode_source(sp, en) for en, _ in toy_pairs], sp)
    assert sum(sp.decode(out) == vi for out, (_, vi) in zip(outputs, toy_pairs)) >= 95


def test_resuming_matches_an_uninterrupted_run(sp, examples, tmp_path):
    config = replace(CONFIG, accumulate=2)
    whole = loop.train(examples, sp, config, tmp_path / "whole", steps=30)
    loop.train(examples, sp, config, tmp_path / "parts", steps=13)
    parts = loop.train(examples, sp, config, tmp_path / "parts", steps=30)
    for a, b in zip(whole.parameters(), parts.parameters()):
        assert torch.allclose(a, b, atol=1e-6)


def test_public_run_rejects_a_checkpoint_with_personal_data(sp, examples, tmp_path):
    loop.train(examples, sp, replace(CONFIG, tier="personal"), tmp_path, steps=1)
    with pytest.raises(ValueError, match="personal"):
        loop.train(examples, sp, CONFIG, tmp_path, steps=2)


def test_log_records_loss_and_validation(sp, examples, tmp_path):
    config = replace(CONFIG, log_every=2, save_every=2)
    loop.train(examples, sp, config, tmp_path, steps=4, valid=examples[:10])
    entries = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [e["step"] for e in entries if "loss" in e] == [2, 4]
    assert [e["step"] for e in entries if "valid_loss" in e] == [2, 4]
