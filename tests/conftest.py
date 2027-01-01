import pytest
import sentencepiece as spm

from envi.data import tokenizer

WHO = ["I", "You", "We", "They", "He"]
WHO_VI = ["Tôi", "Bạn", "Chúng ta", "Họ", "Hắn"]
DO = ["see", "want", "find", "take", "guard"]
DO_VI = ["thấy", "muốn", "tìm", "lấy", "canh"]
WHAT = ["the gate", "a sword", "the king", "some water"]
WHAT_VI = ["cái cổng", "thanh kiếm", "nhà vua", "ít nước"]


@pytest.fixture(scope="session")
def toy_pairs():
    """100 different English and Vietnamese pairs."""
    return [
        (f"{WHO[a]} {DO[b]} {WHAT[c]}.", f"{WHO_VI[a]} {DO_VI[b]} {WHAT_VI[c]}.")
        for a in range(5)
        for b in range(5)
        for c in range(4)
    ]


@pytest.fixture(scope="session")
def sp_path(tmp_path_factory, toy_pairs):
    prefix = tmp_path_factory.mktemp("spm") / "toy"
    tokenizer.train([line for pair in toy_pairs for line in pair] * 20, 400, prefix)
    return prefix.with_suffix(".model")


@pytest.fixture(scope="session")
def sp(sp_path):
    return spm.SentencePieceProcessor(model_file=str(sp_path))
