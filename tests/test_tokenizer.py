import json

import pytest
import sentencepiece as spm

from envi.data import tokenizer
from envi.eval.prompts import STYLE_GUIDE

EN = ["Where are you going?", "I will wait for you here.", "The eastern gate holds.", "Run!"]
VI = ["Bạn đi đâu đấy?", "Tôi sẽ đợi bạn ở đây.", "Cửa đông vẫn trụ được.", "Chạy đi!"]


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    prefix = tmp_path_factory.mktemp("spm") / "tiny"
    tokenizer.train((EN + VI) * 50, 400, prefix)
    return spm.SentencePieceProcessor(model_file=f"{prefix}.model")


def test_style_tags_match_the_styles():
    assert set(tokenizer.STYLES) == set(STYLE_GUIDE)


def test_control_ids_are_fixed(model):
    assert (model.eos_id(), model.unk_id(), model.pad_id(), model.bos_id()) == (0, 1, -1, -1)


def test_every_tag_and_separator_is_one_piece(model):
    for symbol in tokenizer.SYMBOLS:
        pieces = model.encode_as_pieces(f"{symbol} Run!")
        # A space marker may come first; the symbol itself is never split.
        assert [p for p in pieces if p != "\u2581"][0] == symbol
        assert model.piece_to_id(symbol) != model.unk_id()
    assert len(tokenizer.SYMBOLS) == len(set(tokenizer.SYMBOLS))


def test_vietnamese_text_comes_back_unchanged(model):
    for line in VI + ["Hòa bình, {0} nhé: <i>đi</i>..."]:
        assert model.decode(model.encode(line)) == line


def test_unseen_characters_come_back_through_bytes(model):
    line = "Zoë 漢字 🎮"
    assert model.decode(model.encode(line)) == line
    assert model.unk_id() not in model.encode(line)


def test_corpus_takes_all_synthetic_lines_and_a_share_of_web_lines(tmp_path):
    path = tmp_path / "train.jsonl"
    records = [{"en": f"s{i}", "vi": f"t{i}", "source": "deepseek-flash"} for i in range(10)]
    records += [{"en": f"w{i}", "vi": f"x{i}", "source": "finetranslations"} for i in range(1000)]
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")

    lines = list(tokenizer.corpus(path, pairs=110, sources={"deepseek-flash": 10, "finetranslations": 1000}, small=100))

    assert sum(line.startswith("s") for line in lines) == 10
    web = sum(line.startswith("w") for line in lines)
    assert 60 <= web <= 140
    assert len(lines) == 2 * (10 + web)
