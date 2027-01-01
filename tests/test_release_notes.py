import pytest

from envi import release_notes as notes

CHANGES = """# Changes

## 0.2.0
A better model.

### Changes
- Fewer wrong pronouns.
- SRT is faster.

### Upgrade
Download the new zip.

## 0.1.0
First release.

### Changes
- Everything.

### Upgrade
None
"""


def record(weights, dialogue):
    return {"weights": weights, "chrf": {"dialogue": dialogue, "markup": 60.0}}


def test_the_notes_follow_one_format():
    records = {"0.1.0": record("a", 44.9), "0.2.0": record("b", 47.25)}
    assert notes.render("0.2.0", notes.section(CHANGES, "0.2.0"), records, ["model.bin", "spm.model"]) == """A better model.

## Changes
- Fewer wrong pronouns.
- SRT is faster.

## Model
Weights: new

chrF on the test sets, style given; higher is better.

| Test set | 0.2.0 | 0.1.0 |
|---|---|---|
| Dialogue | 47.2 | 44.9 |
| Markup | 60.0 | 60.0 |

## model.zip
`model.bin`, `spm.model`

## Upgrade
Download the new zip.

Install and use: [README](https://github.com/94-lumina/lumina-en2vi#readme). Limits and training data: [model card](https://github.com/94-lumina/lumina-en2vi/blob/main/MODEL_CARD.md).
"""


def test_the_first_release_has_nothing_to_compare_with():
    text = notes.render("0.1.0", notes.section(CHANGES, "0.1.0"), {"0.1.0": record("a", 44.9)}, ["model.bin"])
    assert "| Test set | 0.1.0 | Previous |\n|---|---|---|\n| Dialogue | 44.9 | – |" in text


def test_unchanged_weights_name_the_version_they_came_with():
    records = {v: record("a", 44.9) for v in ["0.1.0", "0.1.1", "0.10.0", "0.2.0"]}
    text = notes.render("0.10.0", notes.section(CHANGES, "0.1.0"), records, [])
    assert "Weights: same as 0.1.0\n" in text
    assert "| Test set | 0.10.0 | 0.2.0 |" in text


@pytest.mark.parametrize("text", ["", "## 0.3.0\nSummary.\n\n### Changes\n- x\n", "## 0.3.0\n\n### Changes\n\n### Upgrade\nNone\n"])
def test_a_missing_or_unfinished_section_is_refused(text):
    with pytest.raises(ValueError, match="0.3.0"):
        notes.section(text, "0.3.0")


def test_an_onnx_archive_gets_its_own_part_before_the_upgrade_note():
    onnx = (["encoder_model.onnx", "cases.json"], {"style_contrast": 53.2, "dialogue": 44.5})
    text = notes.render("0.1.0", notes.section(CHANGES, "0.1.0"), {"0.1.0": record("a", 44.9)}, [], onnx)
    assert ("## model.onnx.zip\n`encoder_model.onnx`, `cases.json`\n\n"
            "int8 ONNX, chrF: dialogue 44.5, style contrast 53.2.\n\n## Upgrade") in text
