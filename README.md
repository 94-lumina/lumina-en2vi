# lumina-en2vi: small English to Vietnamese translation

Status: 0.1.0

A translation model trained from random weights, made for subtitles: games, films, and speech
already turned into English text. It runs on the CPU, takes a speaking style, keeps placeholders
and tags unchanged, and translates SRT files.

The Python package and the command are called `envi`.

It is a small model. Expect mistakes, and read [MODEL_CARD.md](MODEL_CARD.md) before relying on it.

## Install
You need [uv](https://docs.astral.sh/uv/). It fetches Python 3.12 itself.

1. `git clone https://github.com/94-lumina/lumina-en2vi`
2. In its folder, run `uv sync`. This installs CTranslate2 and SentencePiece; no PyTorch, no GPU.
3. Download `model.zip` from the Releases page and unpack it into a folder named `model`, so that
   `model/model.bin` exists.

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
| `--beam N` | above 1: slower, often a bit better |
| `--output PATH` | where to write the subtitle file |
| `--model FOLDER` | another model folder |
| `--threads N` | CPU threads |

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
```python
from pathlib import Path

from envi.translate import Translator

translator = Translator(Path("model"))
translator.translate_batch(["Press [E] to open the door."], ["neutral"])
```
A third argument gives each line up to two previous English lines as context.

## Training
`uv sync --extra train --group data`, then see [data](docs/modules/data.md) and
[training](docs/modules/training.md). The web corpus is public; the synthetic dialogue used for
the styles is not distributed.

## Tests
`uv run --no-sync pytest -q`, after installing the training extra.

## License
Code and model weights: Apache-2.0, see [LICENSE](LICENSE). Data sources: [NOTICE](NOTICE).
