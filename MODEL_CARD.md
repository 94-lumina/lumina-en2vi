# Model card: lumina-en2vi 0.1.2

Status: 0.1.2

## Model
- Task: English to Vietnamese, one line at a time, with a style tag and up to two previous
  English lines.
- Architecture: MarianMT encoder-decoder, 8 / 4 layers, width 640, about 87 million parameters,
  trained from random weights.
- Tokenizer: SentencePiece, 32,000 pieces.
- Release formats: CTranslate2 int8, about 85 MB (`model.zip`), and ONNX int8, about 130 MB
  (`model.onnx.zip`); CPU. ONNX scores within 0.6 chrF of the table below on every set and is
  about 1.5 times slower.
- License: Apache-2.0.

0.1.1 and 0.1.2 have the same weights as 0.1.0. 0.1.1 added `standalone.py` and `cases.json` to
`model.zip`; 0.1.2 added `model.onnx.zip`.

## Intended use
Game and film subtitles and near real-time captions. Not for legal, medical, or other text where
a wrong translation can do harm. It translates one way only.

## Training data
| Stage | Pairs | Made of |
|---|---|---|
| Base | 31.0 million | FineTranslations web pairs, plus 45,000 synthetic lines |
| Styles | 1.0 million | half web pairs, half synthetic dialogue and stories (repeated 4 times) |

- **Web pairs:** the Vietnamese is mostly human-written web text; the English side is machine
  translated from it.
- **Synthetic data is AI-generated:** dialogue written and translated by DeepSeek V4.1 Flash, and
  story scenes written and reviewed with DeepSeek and Gemma 4 31B.
- Sources and licenses: [NOTICE](NOTICE).

## Scores
chrF, higher is better. The test sets are in `testsets/` (500 dialogue, 700 style contrast, 100
glossary, 100 markup lines), written for this project.

| Test set | lumina-en2vi, style given | lumina-en2vi, `neutral` only | OPUS-MT en-vi |
|---|---|---|---|
| Dialogue | 44.8 | 38.8 | 35.6 |
| Style contrast | 53.0 | 35.8 | 37.7 |
| Glossary | 47.7 | 41.3 | 37.1 |
| Markup | 61.7 | 54.2 | 41.3 |

- OPUS-MT takes no style, so the first column has information it does not.
- Part of the training data follows the same pronoun conventions as the test sets. Real subtitles
  will probably score lower.
- Markup scores include the code that protects placeholders; all test lines kept their tokens.
- On the dialogue set, a 12 billion parameter LLM (Gemma 4 12B) scored 50.4.

Latency on a mainstream desktop CPU, 4 threads, one line: median 13 ms, 95th percentile 20 ms.

## Limitations
- Idioms are often translated word for word.
- Sound descriptions such as `[Door slams]` come out wrong.
- Cut-off lines can be translated badly.
- `neutral` still picks kinship pronouns such as anh / em on its own.
- Glossaries are not supported; names and game terms may be translated.
- A lone `<` or `>` in ordinary text is garbled.
- A sentence split back over two subtitle cues can break a Vietnamese compound word.

## Risks
- The web corpus comes from crawled pages. Its ODC-By license covers the compilation, not each
  page's own text. A filter removed likely unlicensed fiction, without guarantee.
- The model can state things the source does not say, and can produce offensive wording,
  especially in the `rough` style.
