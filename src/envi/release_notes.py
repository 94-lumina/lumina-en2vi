"""The description of a release, always in the same shape (docs/ops/release.md)."""

import re

PUBLIC_URL = "https://github.com/94-lumina/lumina-en2vi"
SETS = ["dialogue", "style_contrast", "glossary", "markup"]


def _order(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def section(changes: str, version: str) -> dict[str, str]:
    """The summary, changes and upgrade note written for one version."""
    found = re.search(rf"^## {re.escape(version)}\n(.*?)(?=^## |\Z)", changes, re.MULTILINE | re.DOTALL)
    parts = re.split(r"^### (Changes|Upgrade)\n", found.group(1), flags=re.MULTILINE) if found else [""]
    written = {"Summary": parts[0].strip(), **{name: text.strip() for name, text in zip(parts[1::2], parts[2::2])}}
    missing = [name for name in ("Summary", "Changes", "Upgrade") if not written.get(name)]
    if missing:
        raise ValueError(f"version {version} lacks {', '.join(missing)} in the changes file")
    return written


def _ordered(chrf: dict[str, float]) -> list[str]:
    return sorted(chrf, key=lambda name: SETS.index(name) if name in SETS else len(SETS))


def _listed(files: list[str]) -> str:
    return ", ".join(f"`{name}`" for name in files)


def render(version: str, written: dict[str, str], records: dict[str, dict], files: list[str],
           onnx: tuple[list[str], dict[str, float]] | None = None) -> str:
    """`records` maps each version to the hash of its weights and its chrF per test set.

    `onnx` is the file list and chrF of model.onnx.zip, for releases that have one.
    """
    current = records[version]
    earlier = sorted((v for v in records if _order(v) < _order(version)), key=_order)
    same = next((v for v in earlier if records[v]["weights"] == current["weights"]), None)
    before = records[earlier[-1]]["chrf"] if earlier else {}

    names = _ordered(current["chrf"])
    onnx_part = ""
    if onnx:
        onnx_files, chrf = onnx
        scores = ", ".join(f"{name.replace('_', ' ')} {chrf[name]:.1f}" for name in _ordered(chrf))
        onnx_part = f"## model.onnx.zip\n{_listed(onnx_files)}\n\nint8 ONNX, chrF: {scores}.\n\n"
    rows = "\n".join(
        f"| {name.replace('_', ' ').capitalize()} | {current['chrf'][name]:.1f} | "
        f"{format(before[name], '.1f') if name in before else '–'} |"
        for name in names
    )
    return f"""{written['Summary']}

## Changes
{written['Changes']}

## Model
Weights: {f'same as {same}' if same else 'new'}

chrF on the test sets, style given; higher is better.

| Test set | {version} | {earlier[-1] if earlier else 'Previous'} |
|---|---|---|
{rows}

## model.zip
{_listed(files)}

{onnx_part}## Upgrade
{written['Upgrade']}

Install and use: [README]({PUBLIC_URL}#readme). Limits and training data: [model card]({PUBLIC_URL}/blob/main/MODEL_CARD.md).
"""
