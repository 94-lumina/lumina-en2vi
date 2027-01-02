# lumina-en2vi: small English to Vietnamese translation

Status: 0.3.0

[Tiếng Việt](README.vi.md)

A translation model trained from random weights, made for subtitles: games, films, and speech
already turned into English text. It runs on the CPU, takes a speaking style and a glossary, keeps
placeholders and tags unchanged, and translates SRT files.

The Python package and the command are called `envi`.

It is a small model. Expect mistakes, and read [MODEL_CARD.md](MODEL_CARD.md) before relying on it.

## Install
You need [uv](https://docs.astral.sh/uv/). It fetches Python 3.12 itself.

1. `git clone https://github.com/94-lumina/lumina-en2vi`
2. In its folder, run `uv sync`. This installs CTranslate2 and SentencePiece; no PyTorch, no GPU.
3. Download [model.zip](https://github.com/94-lumina/lumina-en2vi/releases/latest/download/model.zip) (all versions:
   [Releases](https://github.com/94-lumina/lumina-en2vi/releases)) and unpack it into a folder named `model` inside the repository, so
   that `model/model.bin` exists.

## Translate
Windows:
```
.\envi translate "Come with me, I'll show you the way." --style epic
.\envi translate movie.en.srt --style casual
```
Elsewhere, use `uv run python -m envi translate` in place of `.\envi translate`.

Paths are relative to the repository folder; give the full path of a file kept elsewhere.
`movie.en.srt` becomes `movie.vi.srt` beside it. An existing file is replaced only with `--force`,
and the source is never overwritten.

| Option | Meaning |
|---|---|
| `--style NAME` | speaking style, `neutral` by default; one style for a whole file |
| `--glossary FILE` | terms to follow, see below |
| `--beam N` | above 1: slower, often a bit better |
| `--output PATH` | where to write the subtitle file |
| `--model FOLDER` | another model folder |
| `--threads N` | CPU threads |

## Glossary
A text file with one `English = Vietnamese` entry a line; lines starting with `#` are skipped.
```
Warden = Giám Ngục
Iron Gate = Cổng Sắt
```
```
.\envi translate movie.en.srt --style epic --glossary terms.txt
```
An entry matches whole words in any case, also with a final `s`, `es` or `'s`. The model usually
follows it, not always: a warning names each term missing from a translation.

## Styles
| Style | Vietnamese self / addressee | For |
|---|---|---|
| `neutral` | tôi / bạn, or picked from context | narration, menus, general use |
| `casual` | mình / cậu | friends |
| `formal` | tôi / ông, bà, quý vị | official speech |
| `rough` | tao / mày | hostile or very close |
| `epic` | ta / ngươi, ngài | fantasy, myth, medieval settings |
| `older_male` | anh / em | an older man to a younger person |
| `younger_to_male` | em / anh | a younger person to an older man |

## From Python
Save this as `script.py` in the repository folder and run `uv run python script.py`:
```python
from pathlib import Path

from envi.translate import Translator

translator = Translator(Path("model"))
print(translator.translate_batch(["Press [E] to open the door."], ["neutral"]))
```
A third argument gives each line up to two previous English lines as context, and
`glossary=[("Warden", "Giám Ngục")]` gives the terms to follow.

## Use the model without this code
[examples/standalone.py](examples/standalone.py) is one file that needs only `model.zip` and
`pip install ctranslate2 sentencepiece`. Run `python standalone.py model`, or copy it into your own
program. Passing a plain sentence to the model does not work; the input must be:

1. **Normalized:** Unicode NFC, straight quotes, `...`, long dashes as ` - `, single spaces. A line
   all in capitals is put in sentence case.
2. **Markup masked:** `{0}`, `%s`, `<i>`, `[E]` become `[1]`, `[2]`, ... and are put back after.
3. **Pieces in this order**, at most 256, from `spm.model`:
   `<style> <term> English = Vietnamese ... earlier_line <sep> earlier_line <sep> current_line </s>`.
   The style tag is always there; the terms found in the current line (at most 128 pieces) and the
   two earlier English lines are optional.

Decode the first hypothesis with the same `spm.model`.

`model.zip` holds the `standalone.py` and `cases.json` of its own version; use those with that
model.

**Writing this in another language** (Rust, C#, C++, ...): CTranslate2 and SentencePiece are C++
libraries with third-party bindings. Port `standalone.py`, then run your code over
[examples/cases.json](examples/cases.json). Each case has the input (`text`, `style`,
`previous`, sometimes `glossary`), the `pieces` the model must be given (`null`: do not call it) and the final `output`.
The pieces must match exactly; the output matches with the versions named in the file.

## For apps that run ONNX
`model.onnx.zip` on the same release page holds `encoder_model.onnx` and
`decoder_model_merged.onnx` (int8, with a key/value cache), `spm.model`, `config.json` with the
start, end and pad ids, and `cases.json` made with these files. The app prepares its input as
above. Two things to get right in the decoding loop:

- The pad id is also the decoder's first id and is not in `spm.model`: never decode it.
- The cross-attention cache (`present.N.encoder.*`) comes out of the first step only. Keep that
  one; from the second step on these outputs are empty.

`envi.onnx_model.Net` is a working loop to follow.

## Training
`uv sync --extra train --group data`, then see [data](docs/modules/data.md) and
[training](docs/modules/training.md). The web corpus is public; the synthetic dialogue used for
the styles is not distributed.

## Tests
`uv run --no-sync pytest -q`, after installing the training extra.

## License
Code and model weights: Apache-2.0, see [LICENSE](LICENSE). Data sources: [NOTICE](NOTICE).
