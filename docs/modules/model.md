# Model

Status: approved 2026-12-27

## Architecture
MarianMT (encoder-decoder Transformer) with random initial weights.

| Setting | Full | Tiny (pipeline check) |
|---|---|---|
| Encoder / decoder layers | 8 / 4 | 3 / 3 |
| Model width / feed-forward | 640 / 2560 | 256 / 1024 |
| Attention heads | 10 | 4 |
| Vocabulary | 32,000, shared, tied embeddings | 16,000 |
| Parameters (approximate) | 86 million | 10 million |

## Tokenizer
SentencePiece unigram, trained on our cleaned English and Vietnamese text, with byte fallback
so unknown names survive. Style tags, the separators, and a few spare tags for later styles are reserved tokens.

`python -I -m envi.data.tokenizer 32000 16000` trains both sizes on 1 million pairs of the public
build (all synthetic lines included) and writes `data/tokenizer/`.
- Ids: end 0, unknown 1; no start or padding piece. The model adds `<pad>` as one extra last id,
  which also starts the decoder.
- The tokenizer does no Unicode normalization: apply `envi.data.normalize` in training and at
  inference alike.
- Tags are added to the input as ids; encoded as text they get an extra space piece in front.
- On the validation set (32,000 / 16,000): 1.29 / 1.38 pieces per English word, 1.16 / 1.19 per
  Vietnamese syllable, under 0.05% byte pieces, no unknowns, text comes back unchanged.

## Input format
```
<style> [<term> source = target]... previous_line_2 <sep> previous_line_1 <sep> current_line
```
- Term hints are optional and listed only for glossary entries found in the input.
- Output is the Vietnamese translation of `current_line` only.
- Zero to two previous English lines. Training drops context about half the time.
- Source limit 256 tokens; oldest context is dropped first. Target limit 256 tokens.
