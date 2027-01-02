"""Translate a sentence or an SRT file.

Usage: python -m envi translate "Come with me." [--style casual]
       python -m envi translate movie.en.srt [--output movie.vi.srt] [--force]
       --glossary FILE takes one "source = target" entry a line.
"""

import argparse
from pathlib import Path

from envi import glossary
from envi.data.tokenizer import STYLES
from envi.subtitles import parse_srt, render_srt, translate_cues
from envi.translate import Translator

# Where a downloaded release is unpacked, then where a local fine-tune run exports to.
MODEL_FOLDERS = (Path("model"), Path("runs/public/styles5/ct2"))


def default_model() -> Path:
    return next((folder for folder in MODEL_FOLDERS if folder.is_dir()), MODEL_FOLDERS[0])


def _read(path: Path) -> str:
    """Subtitle files in the wild are UTF-8, UTF-16, or an older Windows code page."""
    data = path.read_bytes()
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def _output_path(source: Path) -> Path:
    stem = source.stem
    if stem.lower().endswith((".en", ".eng")):
        stem = stem.rsplit(".", 1)[0]
    return source.with_name(f"{stem}.vi.srt")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="envi translate", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("input", help="a sentence, or the path of an .srt file")
    parser.add_argument("--style", choices=STYLES, default="neutral")
    parser.add_argument("--model", type=Path, default=default_model(), help="exported model folder")
    parser.add_argument("--glossary", type=Path, help="file of `source = target` terms")
    parser.add_argument("--output", type=Path, help="default: NAME.vi.srt beside the source")
    parser.add_argument("--force", action="store_true", help="replace an existing output file")
    parser.add_argument("--beam", type=int, default=1, help="more than 1: slower, often a bit better")
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args(argv)

    source = Path(args.input) if args.input.lower().endswith(".srt") else None
    if source:
        if not source.is_file():
            parser.error(f"no such file: {source}")
        output = args.output or _output_path(source)
        if output.resolve() == source.resolve():
            parser.error("the output would overwrite the source file")
        if output.exists() and not args.force:
            parser.error(f"{output} exists; pass --force to replace it")
        try:
            text = _read(source)
            cues = parse_srt(text)
        except (ValueError, UnicodeDecodeError) as error:
            parser.error(f"{source}: {error}")
    if not args.model.is_dir():
        parser.error(f"no model in {args.model}; download a release and unpack it there (see README.md)")

    try:
        terms = glossary.load(args.glossary) if args.glossary else []
    except (OSError, ValueError) as error:
        parser.error(f"{args.glossary}: {error}")

    translator = Translator(args.model, threads=args.threads)

    def translate(texts, styles, previous):
        return translator.translate_batch(texts, styles, previous, beam_size=args.beam, glossary=terms)

    if not source:
        print(translate([args.input], [args.style], [()])[0])
        return
    translated = render_srt(translate_cues(cues, args.style, translate))
    newline = "\r\n" if "\r\n" in text else "\n"
    # With a BOM, players do not mistake the Vietnamese for another encoding.
    output.write_text(translated, encoding="utf-8-sig", newline=newline)
    print(f"{len(cues)} cues -> {output}")


if __name__ == "__main__":
    main()
