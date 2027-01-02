"""Put the public files into a clone of the public repository and pack the model.

Writes dist/model.zip, dist/model.onnx.zip and the release notes.

Usage: python -m envi release --repo FOLDER [--run runs/public/styles4] [--force]

Nothing is committed or pushed. All checks run before anything is written.
"""

import argparse
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import zipfile
from pathlib import Path

from envi import release_notes
from envi.hygiene import local_private_terms, scan_text

# What the public repository holds. A name ending in "/" takes the whole folder.
PUBLIC = [
    ".gitattributes",
    ".githooks/",
    ".gitignore",
    "LICENSE",
    "MODEL_CARD.md",
    "NOTICE",
    "README.md",
    "README.vi.md",
    "docs/modules/",
    "envi.cmd",
    "examples/",
    "pyproject.toml",
    "src/envi/",
    "testsets/",
    "tests/",
    "uv.lock",
]
MODEL_FILES = ["config.json", "model.bin", "shared_vocabulary.json", "spm.model"]
# Packed with the model, so that each download holds the code and the cases of its own version.
EXTRAS = {name: Path(name).name for name in (
    "LICENSE", "NOTICE", "MODEL_CARD.md", "examples/standalone.py", "examples/cases.json")}
CHANGES, SCORES = "docs/ops/changes.md", "docs/ops/scores.json"
_PRIVATE_BLOCK = re.compile(r"^<!-- private -->\n.*?^<!-- /private -->\n", re.MULTILINE | re.DOTALL)
_PRIVATE_MARK = re.compile(r"<!-- /?private -->")


class Refused(Exception):
    """The release would leak something, destroy something, or publish a wrong model."""


def _git(folder: Path, *args: str) -> str:
    result = subprocess.run(["git", *args], cwd=folder, capture_output=True, check=True)
    return result.stdout.decode("utf-8")


def _check_target(source: Path, target: Path, force: bool) -> None:
    source, target = source.resolve(), target.resolve()
    if target == source or source in target.parents or target in source.parents:
        raise Refused("the public folder must be outside the working repository")
    if not (target / ".git").is_dir():
        raise Refused(f"{target} is not a git repository; clone the public repository there first")
    # A copy of the working repository would carry every private note in its history.
    has_commits = subprocess.run(["git", "rev-parse", "-q", "--verify", "HEAD"], cwd=target, capture_output=True)
    if has_commits.returncode == 0:
        for root in _git(target, "rev-list", "--max-parents=0", "HEAD").split():
            if subprocess.run(["git", "cat-file", "-e", root], cwd=source, capture_output=True).returncode == 0:
                raise Refused(f"{target} shares the private history; it is not the public repository")
    if not force and _git(target, "status", "--porcelain").strip():
        raise Refused(f"{target} has uncommitted changes; commit them or pass --force to discard them")


def _public_files(source: Path) -> dict[str, bytes]:
    """The tracked public files as they go out, private parts of documents removed."""
    if _git(source, "status", "--porcelain").strip():
        raise Refused("commit the working repository first, so a release matches a commit")
    files = {}
    for name in filter(None, _git(source, "ls-files", "-z").split("\0")):
        if not any(name.startswith(entry) if entry.endswith("/") else name == entry for entry in PUBLIC):
            continue
        data = (source / name).read_bytes()
        if name.endswith(".md"):
            text = _PRIVATE_BLOCK.sub("", data.decode("utf-8").replace("\r\n", "\n"))
            if _PRIVATE_MARK.search(text):
                raise Refused(f"{name}: a private block is not closed, or a mark is not on its own line")
            data = text.encode("utf-8")
        files[name] = data
    return files


def _check_model(run: Path) -> Path:
    checkpoint, export = run / "best.pt", run / "ct2"
    missing = [str(path) for path in [checkpoint, *(export / name for name in MODEL_FILES)] if not path.is_file()]
    if missing:
        raise Refused(f"missing {', '.join(missing)}; train and export the run first")

    import torch  # only the training machine releases; translating does not need it

    tiers = torch.load(checkpoint, map_location="cpu", weights_only=True).get("tiers")
    if tiers != ["public"]:
        raise Refused(f"{checkpoint} was trained on tiers {tiers}; only public data, never personal, may be released")
    if (export / "model.bin").stat().st_mtime < checkpoint.stat().st_mtime:
        raise Refused(f"the export in {export} is older than {checkpoint}; export the run again")
    return export


def _version(source: Path) -> str:
    return tomllib.loads((source / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]


def _score(source: Path, export: Path) -> dict[str, float]:
    """chrF of this export on each test set, with the style of every line given."""
    from envi.eval import runner
    from envi.eval.prompts import contexts
    from envi.translate import Translator

    translator = Translator(export, threads=4)

    def translate_set(rows):
        return translator.translate_batch([r["english"] for r in rows], [r["style"] for r in rows], contexts(rows))

    with tempfile.TemporaryDirectory() as out:
        summary = runner.evaluate(translate_set, source / "testsets", Path(out))
    return {name: round(result["chrf"], 1) for name, result in summary["sets"].items()}


def _build_onnx(source: Path, run: Path, work: Path) -> tuple[Path, dict[str, float]]:
    """model.onnx.zip from the same checkpoint, and its chrF."""
    from envi import onnx_model

    try:
        archive = onnx_model.build(source, run, work)
    except onnx_model.Failed as error:
        raise Refused(str(error)) from error
    return archive, onnx_model.score(source, work / "int8")


def _release_notes(source: Path, export: Path, onnx: tuple[list[str], dict[str, float]]) -> str:
    version = _version(source)
    changes, scores = source / CHANGES, source / SCORES
    try:
        written = release_notes.section(changes.read_text(encoding="utf-8") if changes.is_file() else "", version)
    except ValueError as error:
        raise Refused(f"{CHANGES}: {error}") from error

    records = json.loads(scores.read_text(encoding="utf-8")) if scores.is_file() else {}
    record = {"weights": hashlib.sha256((export / "model.bin").read_bytes()).hexdigest(),
              "chrf": _score(source, export)}
    if records.get(version) != record:
        records[version] = record
        scores.parent.mkdir(parents=True, exist_ok=True)
        scores.write_text(json.dumps(records, indent=1) + "\n", encoding="utf-8", newline="\n")
        raise Refused(f"wrote the scores of {version} to {SCORES}; check them, commit and run again")
    return release_notes.render(version, written, records, [*MODEL_FILES, *EXTRAS.values()], onnx)


def _check_cases(source: Path, export: Path) -> None:
    """The example must give, with this very model, what cases.json says it gives."""
    version = _version(source)
    expected = json.loads((source / "examples/cases.json").read_text(encoding="utf-8"))
    if expected["model"] != version:
        raise Refused(f"examples/cases.json is for version {expected['model']}, not {version}")

    spec = importlib.util.spec_from_file_location("make_cases", source / "examples/make_cases.py")
    make_cases = importlib.util.module_from_spec(spec)
    sys.modules.pop("standalone", None)  # take the one beside make_cases.py
    spec.loader.exec_module(make_cases)
    if make_cases.run(export.resolve(), expected["cases"]) != expected["cases"]:
        raise Refused("this model does not give what examples/cases.json says; "
                      "run examples/make_cases.py on it, check the differences and commit")


def _check_personal_details(source: Path, files: dict[str, bytes]) -> None:
    terms = local_private_terms(source)
    findings = [
        f"{finding.path}:{finding.line}: {finding.rule}"
        for name, data in files.items()
        for finding in scan_text(data.decode("utf-8", errors="replace"), name, terms)
    ]
    if findings:
        raise Refused("personal details found:\n  " + "\n  ".join(findings))


def _replace_tree(target: Path, files: dict[str, bytes]) -> None:
    """Replace the repository's files. Its history and what git ignores (.venv, model/) stay."""
    old = _git(target, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    for name in filter(None, old.split("\0")):
        path = target / name
        path.unlink(missing_ok=True)
        for folder in path.parents:
            if folder == target or not folder.is_dir() or any(folder.iterdir()):
                break
            folder.rmdir()
    for name, data in files.items():
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def release(source: Path, target: Path, run: Path, dist: Path, force: bool = False) -> Path:
    """Fill the public folder and write the model archive; returns the archive."""
    _check_target(source, target, force)
    files = _public_files(source)
    export = _check_model(run)
    _check_cases(source, export)
    with tempfile.TemporaryDirectory() as work:
        onnx_archive, onnx_scores = _build_onnx(source, run, Path(work))
        with zipfile.ZipFile(onnx_archive) as packed:
            onnx_files = packed.namelist()
            onnx_cases = packed.read("cases.json")
        description = _release_notes(source, export, (onnx_files, onnx_scores))
        going_out = {"config.json": (export / "config.json").read_bytes(), "onnx/cases.json": onnx_cases,
                     "release-notes.md": description.encode()}
        _check_personal_details(source, files | going_out)

        dist.mkdir(parents=True, exist_ok=True)
        (dist / "release-notes.md").write_text(description, encoding="utf-8", newline="\n")
        shutil.copyfile(onnx_archive, dist / onnx_archive.name)
    archive = dist / "model.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as packed:
        for name in MODEL_FILES:
            packed.write(export / name, name)
        for name, packed_name in EXTRAS.items():
            packed.writestr(packed_name, files[name])
    _replace_tree(target, files)
    return archive


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="envi release", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--repo", type=Path, required=True, help="a clone of the public repository")
    parser.add_argument("--run", type=Path, default=Path("runs/public/styles4"), help="the training run to release")
    parser.add_argument("--force", action="store_true", help="discard uncommitted changes in the public folder")
    args = parser.parse_args(argv)
    try:
        archive = release(Path.cwd(), args.repo, args.run, Path("dist"), args.force)
    except Refused as error:
        parser.error(str(error))
    print(f"public files -> {args.repo}\nmodel -> {archive} ({archive.stat().st_size / 1e6:.0f} MB)")
    print("release notes -> dist/release-notes.md")
    print("Nothing is committed. Review the changes there, then commit and push (docs/ops/release.md).")


if __name__ == "__main__":
    main()
