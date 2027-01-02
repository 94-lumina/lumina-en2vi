# Model card: lumina-en2vi 0.2.0

Status: 0.2.0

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

0.2.0 has new weights: the same base, with the style stage trained again on more data. 0.1.1 and
0.1.2 had the same weights as 0.1.0.

## Intended use
Game and film subtitles and near real-time captions. Not for legal, medical, or other text where
a wrong translation can do harm. It translates one way only.

## Training data
| Stage | Pairs | Made of |
|---|---|---|
| Base | 31.0 million | FineTranslations web pairs, plus 45,000 synthetic lines |
| Styles | 1.1 million | half web pairs, half synthetic dialogue, stories and gap lines (repeated 4 times) |

- **Web pairs:** the Vietnamese is mostly human-written web text; the English side is machine
  translated from it.
- **Synthetic data is AI-generated:** dialogue written and translated by DeepSeek V4.1 Flash, and
  story scenes written and reviewed with DeepSeek and Gemma 4 31B.
- **Gap lines:** about 14,400 single lines for things the model got wrong. The English comes from
  Tatoeba, Open English WordNet, Common Voice, public-domain books, or DeepSeek; DeepSeek wrote
  the Vietnamese. About a fifth of the training lines are also written in lower case, without a
  final period, or capitalised like a name.
- Sources and licenses: [NOTICE](NOTICE).

## Scores
chrF, higher is better. The test sets are in `testsets/` (500 dialogue, 700 style contrast, 100
glossary, 100 markup lines), written for this project.

| Test set | lumina-en2vi, style given | lumina-en2vi, `neutral` only | OPUS-MT en-vi |
|---|---|---|---|
| Dialogue | 44.4 | 38.1 | 35.6 |
| Style contrast | 53.9 | 36.6 | 37.7 |
| Glossary | 48.2 | 41.9 | 37.1 |
| Markup | 64.5 | 55.1 | 41.3 |

- `testsets/probe.csv` (100 lines of mistakes seen in earlier versions, not reviewed) scores
  54.7. Part of the training data was collected for those mistakes.
- OPUS-MT takes no style, so the first column has information it does not.
- Part of the training data follows the same pronoun conventions as the test sets. Real subtitles
  will probably score lower.
- Markup scores include the code that protects placeholders; all test lines kept their tokens.
- On the dialogue set, a 12 billion parameter LLM (Gemma 4 12B) scored 50.4.

Latency on a mainstream desktop CPU, 4 threads, one line: median 13 ms, 95th percentile 20 ms.

## Limitations
- Idioms are often translated word for word.
- Rare and old-fashioned words are still often wrong.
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
