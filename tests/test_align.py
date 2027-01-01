"""Tests for sentence alignment, with letter counts standing in for embeddings."""

import torch

from envi.data.align import align


def embed(texts):
    """Sentences made of the same letters count as translations of each other."""
    vectors = torch.zeros(len(texts), 26)
    for row, text in enumerate(texts):
        for char in text.lower():
            if "a" <= char <= "z":
                vectors[row, ord(char) - ord("a")] += 1
    return torch.nn.functional.normalize(vectors, dim=1)


def pairs(en, vi):
    return [(p.en, p.vi) for p in align(en, vi, embed, min_score=0.9)]


def test_one_to_one():
    assert pairs(["aaa.", "bbb."], ["AAA!", "BBB!"]) == [("aaa.", "AAA!"), ("bbb.", "BBB!")]


def test_two_english_sentences_for_one_vietnamese_and_the_reverse():
    assert pairs(["aaa.", "bbb.", "ccc."], ["aaa bbb.", "ccc."]) == [("aaa. bbb.", "aaa bbb."), ("ccc.", "ccc.")]
    assert pairs(["aaa bbb."], ["aaa.", "bbb."]) == [("aaa bbb.", "aaa. bbb.")]


def test_sentences_without_a_partner_are_dropped():
    assert pairs(["aaa.", "zzz.", "bbb."], ["aaa.", "bbb.", "qqq."]) == [("aaa.", "aaa."), ("bbb.", "bbb.")]


def test_positions_refer_to_the_english_sentence():
    assert [p.pos for p in align(["aaa.", "zzz.", "bbb."], ["aaa.", "bbb."], embed, min_score=0.9)] == [0, 2]


def test_empty_side_gives_nothing():
    assert pairs([], ["aaa."]) == [] and pairs(["aaa."], []) == []
