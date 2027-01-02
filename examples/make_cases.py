"""Fill cases.json with what standalone.py sends to the model and gets back.

    python make_cases.py FOLDER_OF_THE_UNPACKED_MODEL

Only needed after a new model or a change to standalone.py. To add a case, give it "text",
"style", "previous" and
if wanted "glossary", then run this.
"""

import json
import sys
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import standalone  # noqa: E402


def run(folder, cases):
    """The cases with "pieces" (null when the model is not called) and "output" filled in."""
    model = standalone.Model(folder)
    sent = []
    prepare = standalone.source_pieces

    def record(*args, **kwargs):
        sent.append(prepare(*args, **kwargs))
        return sent[-1]

    standalone.source_pieces = record
    try:
        filled = []
        for case in cases:
            sent.clear()
            output = model.translate(case["text"], case["style"], case["previous"], case.get("glossary", ()))
            filled.append(
                {key: case[key] for key in ("text", "style", "previous", "glossary") if key in case}
                | {"pieces": sent[0] if sent else None, "output": output}
            )
        return filled
    finally:
        standalone.source_pieces = prepare


def main():
    path = HERE / "cases.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["made_with"] = {name: version(name) for name in ("ctranslate2", "sentencepiece")}
    data["cases"] = run(sys.argv[1] if len(sys.argv) > 1 else "model", data["cases"])
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(data['cases'])} cases -> {path}")


if __name__ == "__main__":
    main()
