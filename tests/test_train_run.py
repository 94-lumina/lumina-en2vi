import json

import torch

from envi.train import loop, model, run

MICRO = model.Size(encoder_layers=1, decoder_layers=1, width=64, feed_forward=128, heads=2)


def dataset(folder, pairs):
    folder.mkdir()
    records = [
        {"en": en, "vi": vi, "style": "neutral", "source": "deepseek-flash", "tier": "public", "prev": []}
        for en, vi in pairs
    ]
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    for name in ("train.jsonl", "valid.jsonl"):
        (folder / name).write_text(text, encoding="utf-8")
    stats = {"train": len(records), "train_source": {"deepseek-flash": len(records)}}
    (folder / "stats.json").write_text(json.dumps(stats), encoding="utf-8")
    return folder


def test_a_run_records_what_it_was_made_from(sp_path, toy_pairs, tmp_path):
    config = loop.Config(size=MICRO, batch_tokens=200, accumulate=2, warmup=10)
    run.start(tmp_path / "run", dataset(tmp_path / "data", toy_pairs), sp_path, config, epochs=1)

    record = json.loads((tmp_path / "run" / "run.json").read_text(encoding="utf-8"))
    assert record["tokenizer"] == str(sp_path)
    assert record["pairs"] == 100 and record["config"]["seed"] == 1
    assert record["data"]["train"] == 100
    state = torch.load(tmp_path / "run" / "checkpoint.pt", weights_only=True)
    assert state["step"] == record["steps"] > 0
    assert state["epoch"] == 0
