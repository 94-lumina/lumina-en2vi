"""One short entry point for the everyday commands.

Usage: python -m envi train NAME [...]   a training run (see envi.train.run)
       python -m envi prepare            web files, dataset and tokens for the public build
       python -m envi stories FOLDER     import reviewed story files
       python -m envi translated [...]   import the translated English files
       python -m envi styles [...]       the training set of the style stage
       python -m envi review [...]       the page for checking synthetic lines
       python -m envi translate [...]    translate a sentence or an SRT file
       python -m envi release [...]      the public files and the model archive
       python -m envi onnx [...]         model.onnx.zip, for apps that run ONNX
       python -m envi backup [...]       zip the data and models that git does not hold
"""

import importlib
import sys

COMMANDS = {
    "train": [("envi.train.run", None)],
    # None passes on what the user typed; prepare takes nothing and always does the same.
    "prepare": [
        ("envi.data.fetch", ["1", "5"]),
        ("envi.data.build", ["public"]),
        ("envi.train.cache", ["public", "full"]),
    ],
    "stories": [("envi.data.stories", None)],
    "translated": [("envi.data.translated", None)],
    "styles": [("envi.data.styles", None)],
    "review": [("envi.review.__main__", None)],
    "translate": [("envi.translate_cli", None)],
    "release": [("envi.release", None)],
    "backup": [("envi.backup", None)],
    "onnx": [("envi.onnx_model", None)],
}


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    command, rest = (argv[0], argv[1:]) if argv else (None, [])
    if command not in COMMANDS or (command == "prepare" and rest):
        print(__doc__, file=sys.stderr)
        raise SystemExit(2)
    for name, fixed in COMMANDS[command]:
        sys.argv = [f"envi {command}", *(rest if fixed is None else fixed)]
        importlib.import_module(name).main()


if __name__ == "__main__":
    main()
