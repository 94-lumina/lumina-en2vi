"""Score an exported model on the test sets, on the CPU.

Usage: python -I -m envi.eval.exported EXPORT_DIR
Writes outputs and summary.json to EXPORT_DIR/eval/.
"""

import argparse
import json
from pathlib import Path

from envi.eval import runner
from envi.eval.prompts import contexts
from envi.translate import Translator


def main() -> None:
    parser = argparse.ArgumentParser(prog="envi.eval.exported", description=__doc__)
    parser.add_argument("export_dir", type=Path)
    args = parser.parse_args()

    translator = Translator(args.export_dir)

    def translate_set(rows: list[dict]) -> list[str]:
        return translator.translate_batch(
            [row["english"] for row in rows], [row["style"] for row in rows], contexts(rows)
        )

    summary = runner.evaluate(translate_set, Path("testsets"), args.export_dir / "eval")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
