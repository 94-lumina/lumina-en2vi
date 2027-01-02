# Inference

Status: approved 2026-12-27

## Export
CTranslate2 with int8 weights. Release: model, tokenizer, model card, license, attribution.
`.\envi release --repo FOLDER` fills a clone of the public repository and writes `dist/model.zip`
and `dist/model.onnx.zip`;
it commits nothing (steps: docs/ops/release.md). It refuses a checkpoint trained on anything but public data, an export older
than its checkpoint, a model that does not reproduce `examples/cases.json`, uncommitted work, personal details, and a folder that is not the public
repository. Blocks marked private in the documents are left out.

`python -I -m envi.export RUN_DIR` writes `RUN_DIR/ct2/` (int8, with the tokenizer). The library
so far is `envi.translate.Translator.translate_batch(texts, styles, previous)`, which keeps
placeholders and tags, and `.\envi translate` (a sentence or an SRT file, see `--help`). The
glossary and VTT files are not written yet.

`uv sync` installs what translating needs (CTranslate2 and SentencePiece, no PyTorch).

A line written all in capitals is put in sentence case first; the model reads capitals as noise.

`python -m envi onnx` writes `dist/model.onnx.zip` (`envi.onnx_model`): fp32 graphs from optimum
in a temporary environment with pinned versions, the output layer folded into a constant so the
quantizer can reach it, int8 for MatMul and Gather, then cases made with the packed files.
2027-01-01, dialogue / glossary / markup / style chrF: 44.5 / 47.5 / 61.1 / 53.2.

## API
```
translate(text, context=[], style="neutral", glossary={}) -> str
translate_batch(items) -> list[str]
```
A CLI wraps the same library for single lines and subtitle files. Greedy decoding by default,
beam search as an option. Thread count is configurable.

## Placeholders and tags
The tokens are those of `envi.markup.PROTECTED`: `{0}`, `%s`, `<i>`, `{\an8}`, `[E]`, `\n`.
The model loses them as written, so they never reach it:
1. Override codes at the start and tag pairs around the whole line are cut off and put back.
2. The others are masked as `[1]`, `[2]`, ... (the shape the model carries over reliably),
   then restored; opening and closing tags stay against their words.
3. If a mask is lost, repeated, or a tag closes before it opens, the words between the tokens
   are translated one part at a time and a warning is logged. Reads worse, never breaks a token.

A line with no letters outside its tokens is returned unchanged. Tokens are removed from context
lines.

## Glossary
The user supplies `source = target` entries. Matching entries are passed as term hints. If a
requested target is missing from the output, a warning is reported.

`.\envi translate --glossary FILE` reads one entry a line; only a model trained with term
hints (0.3.0 and later) follows them. An entry matches whole
words of the current line, ignoring case and a final `s`, `es` or `'s`, longest first. Hints are
kept when context is dropped. Evaluation passes each glossary row's terms to the model.

## Subtitle files (SRT, VTT)
1. Join cues that form one sentence (`envi.subtitles`): at most 3, no pause over 1 s, no new
   speaker, and the same italics and position. Lyrics are never joined.
2. Translate with the two previous sentences as context; a pause over 10 s starts afresh.
3. Split the Vietnamese back over the original cues by length, preferring punctuation, and wrap
   long lines in two. Timestamps and cue numbers are never changed.

One style applies to the whole file. A split can fall inside a Vietnamese compound word. VTT is
not written.

## Real-time use
The caller sends each line or partial line. A partial line is translated as it is, without
completing it, and the caller replaces it when the full line arrives.

## Required tests
Placeholders survive unchanged; cue count and timestamps are preserved; empty, very long, and
non-English input does not crash.
