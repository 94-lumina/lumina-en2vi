"""examples/cases.json is what someone porting the example to another language checks against."""

import importlib.util
import json
from pathlib import Path

import pytest

from envi.translate_cli import default_model

EXAMPLES = Path(__file__).parents[1] / "examples"
CASES = json.loads((EXAMPLES / "cases.json").read_text(encoding="utf-8"))["cases"]


def load(name):
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_cases_reach_every_rule():
    standalone = load("standalone")
    assert {case["style"] for case in CASES} == set(standalone.STYLES)
    texts = " ".join(case["text"] for case in CASES)
    for mark in ["\u2014", "\u2013", "--", "\u201c", "\u2019", "\u2026", "<i>", "<b>", "{0}", "%s", "\\n"]:
        assert mark in texts, mark
    assert any(case["text"].isupper() for case in CASES)
    assert any(len(case["previous"]) > 2 for case in CASES)
    assert any(case["pieces"] is None for case in CASES)
    assert any(case["pieces"] and "<term>" in case["pieces"] for case in CASES)
    # A long context: the oldest line must be dropped to stay within the limit.
    assert any(
        case["pieces"] and case["pieces"].count("<sep>") < min(len(case["previous"]), 2) for case in CASES
    )
    assert all(len(case["pieces"] or []) <= standalone.MAX_TOKENS for case in CASES)


@pytest.mark.skipif(not default_model().is_dir(), reason="needs the released model")
def test_the_released_model_reproduces_every_case():
    make_cases = load("make_cases")
    assert make_cases.run(default_model(), CASES) == CASES
