# Evaluation

Status: approved 2026-12-27

## Test sets (frozen before any training)
| Set | Size | Source |
|---|---|---|
| Dialogue | 500 lines in scenes | Written for this project, Vietnamese reviewed by a person |
| Style contrast | 100 lines x 7 styles | Written for this project, reviewed |
| Markup and cut-off lines | 100 lines | Written for this project |
| Glossary | 100 lines with term lists | Written for this project, reviewed |
| Probe | 100 lines | Rare words, fixed phrases, "To ..." lines, casing; not yet reviewed |
| General | Public benchmark such as FLORES | Evaluation only; check license, do not redistribute |

A teacher model may draft Vietnamese references, but each one is checked by a person.
The teacher that drafted them is not the only judge of quality.

Files live in `testsets/`. `dialogue.csv` (UTF-8 with BOM) has one line per row; rows of one
`scene` are consecutive, so earlier rows are the context. The reviewer corrects `vietnamese`,
and writes `x` in `reviewed`. Progress: D001-D500 reviewed (complete). `style_contrast.csv` has one row per source line and style;
C001-C700 reviewed (complete). `markup.csv` (M001-M100) holds markup and cut-off
lines; placeholders and tags must appear unchanged. Reviewed (complete). Proper names, including
item and character names inside tags, stay in English unless a glossary says otherwise.
`glossary.csv` (G001-G100) lists `source = target` terms per line. Reviewed (complete).
`probe.csv` (P001-P100) checks reported faults; terms marked `held_out` are kept out of collected
training lines, to show whether the model learned more than the listed words.
These references are for evaluation only and are never used as training data or prompts.

## Metrics
- chrF and BLEU with sacreBLEU.
- Style accuracy: pronoun rules, plus a hand check of 100 outputs.
- Human rating of 100 dialogue lines: meaning correct, natural, pronouns consistent.
- Glossary accuracy: share of requested terms present in the output.
- Latency p50 and p95, peak memory, model size, at a fixed thread count.

## Baselines
OPUS-MT en-vi run the same way, and the teacher model as a quality ceiling.
Run: `python -m envi.eval.opus_baseline --beam 1` (outputs under `runs/baselines/`).

OPUS-MT en-vi, int8, 4 CPU threads, 75 MB, measured 2026-12-27. It gets the current line only:
no style, context, or glossary.
| Set | chrF beam 1 / 4 | BLEU beam 1 / 4 | Other (beam 1) |
|---|---|---|---|
| dialogue | 35.6 / 36.3 | 18.0 / 18.6 | |
| style_contrast | 37.7 / 37.5 | 21.4 / 21.1 | |
| markup | 41.3 / 43.3 | 30.4 / 32.3 | tokens preserved 27% |
| glossary | 37.1 / 36.3 | 19.2 / 19.7 | term accuracy 20% |

Latency per line, p50 / p95: 25 / 40 ms at beam 1, 31 / 48 ms at beam 4.
Scores use one reference per line, so compare models with each other, not with other benchmarks.

Tiny pipeline model (10 M parameters, 11 MB int8), 4 CPU threads, greedy, with style and context,
2026-12-27. Export with `python -I -m envi.export RUN_DIR`, then `python -I -m envi.eval.exported
RUN_DIR/ct2`.
| Set | chrF | BLEU | Other |
|---|---|---|---|
| dialogue | 36.9 | 20.5 | |
| style_contrast | 45.6 | 28.2 | a pronoun of the asked style in 598 of 600 checked lines |
| markup | 36.3 | 19.9 | tokens preserved 10% |
| glossary | 32.8 | 16.0 | term accuracy 13% (term hints not trained) |

Latency per line p50 / p95: 3 / 5 ms. The pronoun count checks presence only; spot checks show
speaker and listener sometimes swapped.

Teacher candidates, 4-bit on GPU, greedy, measured 2026-12-27. They get style, context and
glossary (`python -m envi.eval.teacher NAME`, `--group teacher`).
| Measure | Gemma 4 12B | Gemma 4 E4B | Qwen3.5 9B |
|---|---|---|---|
| chrF dialogue / style_contrast | 50.4 / 60.0 | 46.9 / 57.0 | 42.3 / 49.6 |
| chrF markup / glossary | 72.0 / 70.6 | 64.8 / 69.0 | 61.0 / 65.9 |
| Tokens preserved / term accuracy | 100% / 97% | 92% / 94% | 97% / 98% |
| Lines per second (batch 8 / 16 / 16) | 4.5 | 7.8 | 8.0 |

All models sometimes swap speaker and listener (12B less in spot checks), and the Gemma models
write "Ông/Bà" in formal lines. Synthetic data needs filters for both.

## Style stage
Fine-tuned model, int8, greedy, 2027-01-01. chrF with the style tag / with `neutral` only: dialogue
44.8 / 38.8, style contrast 53.0 / 35.8, glossary 47.7 / 41.3, markup 61.7 / 54.2, every
protected token kept. Latency on 4 CPU threads: p50 13 ms, p95 20 ms.
