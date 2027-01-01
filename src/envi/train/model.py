"""The Marian encoder-decoder, with random weights."""

from dataclasses import dataclass

import torch
from transformers import MarianConfig, MarianMTModel


@dataclass(frozen=True)
class Size:
    encoder_layers: int
    decoder_layers: int
    width: int
    feed_forward: int
    heads: int


SIZES = {"tiny": Size(3, 3, 256, 1024, 4), "full": Size(8, 4, 640, 2560, 10)}


def build(size: Size, vocab_size: int) -> MarianMTModel:
    """`vocab_size` counts the tokenizer's pieces plus <pad>, which is the last id.

    <pad> also starts the decoder, and its embedding stays zero: that is how Marian models, and
    CTranslate2 running them, begin a translation.
    """
    pad = vocab_size - 1
    config = MarianConfig(
        vocab_size=vocab_size,
        encoder_layers=size.encoder_layers,
        decoder_layers=size.decoder_layers,
        d_model=size.width,
        encoder_ffn_dim=size.feed_forward,
        decoder_ffn_dim=size.feed_forward,
        encoder_attention_heads=size.heads,
        decoder_attention_heads=size.heads,
        max_position_embeddings=512,
        scale_embedding=True,
        share_encoder_decoder_embeddings=True,
        tie_word_embeddings=True,
        pad_token_id=pad,
        decoder_start_token_id=pad,
        eos_token_id=0,
        bos_token_id=None,
        forced_eos_token_id=None,
    )
    built = MarianMTModel(config)
    zero_padding(built)
    return built


@torch.no_grad()
def zero_padding(built: MarianMTModel) -> None:
    built.model.shared.weight[built.config.pad_token_id].zero_()
