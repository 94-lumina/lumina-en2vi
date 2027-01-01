import json

import torch

from envi import export, inputs
from envi.train import data, loop, model
from envi.translate import Translator

MICRO = model.Size(encoder_layers=2, decoder_layers=2, width=128, feed_forward=256, heads=4)


def test_exported_model_matches_the_pytorch_model(sp, sp_path, toy_pairs, tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text(
        "".join(
            json.dumps({"en": en, "vi": vi, "style": "epic", "source": "s", "tier": "public", "prev": ["We."]}) + "\n"
            for en, vi in toy_pairs
        ),
        encoding="utf-8",
    )
    examples = data.load(path, sp, "public")
    config = loop.Config(size=MICRO, batch_tokens=400, accumulate=1, lr=3e-3, warmup=50, save_every=1000)
    # Part way through training, so outputs differ from line to line without being memorized.
    trained = loop.train(examples, sp, config, tmp_path / "run", steps=150).eval()

    export.export(trained, sp_path, tmp_path / "ct2", quantization=None)
    translator = Translator(tmp_path / "ct2", compute_type="float32")

    lines = [en for en, _ in toy_pairs[::7]]
    with torch.no_grad():
        expected = loop.greedy(trained, [inputs.encode_source(sp, line, "epic", ["We."]) for line in lines], sp)
    got = translator.translate_batch(lines, ["epic"] * len(lines), [["We."]] * len(lines))
    assert got == [sp.decode(out) for out in expected]
    assert len(set(got)) > 1
