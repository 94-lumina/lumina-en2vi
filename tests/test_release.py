import hashlib
import json
import os
import subprocess
import zipfile

import pytest
import torch

from envi import release


SCORES = {"dialogue": 40.0}


@pytest.fixture(autouse=True)
def no_real_scoring(monkeypatch):
    monkeypatch.setattr(release, "_score", lambda source, export: SCORES)


@pytest.fixture(autouse=True)
def no_real_onnx(monkeypatch):
    """Stands in for the export: writes an archive and returns its scores."""

    def build(source, run_dir, work):
        archive = work / "model.onnx.zip"
        with zipfile.ZipFile(archive, "w") as packed:
            packed.writestr("encoder_model.onnx", "x")
            packed.writestr("cases.json", "{}")
        return archive, {"dialogue": 39.5}

    monkeypatch.setattr(release, "_build_onnx", build)


def scores_file(source):
    return source / "docs/ops/scores.json"


def git(folder, *args):
    identity = ["-c", "user.name=t", "-c", "user.email=t@" + "example.invalid", "-c", "core.hooksPath="]
    subprocess.run(["git", *identity, *args], cwd=folder, check=True, capture_output=True)


def write(folder, name, text="x\n"):
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def commit(folder, message="add"):
    git(folder, "add", "-A")
    git(folder, "commit", "-q", "-m", message)


@pytest.fixture
def source(tmp_path):
    folder = tmp_path / "work"
    folder.mkdir()
    git(folder, "init", "-q")
    for name in ["README.md", "MODEL_CARD.md", "NOTICE", "LICENSE", "pyproject.toml", "src/envi/a.py",
                 "tests/test_a.py", "testsets/t.csv", "AGENTS.md", "docs/README.md", "docs/plan/README.md",
                 "docs/decisions.md"]:
        write(folder, name)
    write(folder, "docs/modules/data.md", "shared\n<!-- private -->\nsecret plan\n<!-- /private -->\nend\n")
    write(folder, "pyproject.toml", '[project]\nversion = "1.2.3"\n')
    write(folder, "examples/standalone.py")
    # Stands in for the real one: "translating" returns what the model folder's config says.
    write(folder, "examples/make_cases.py", "def run(folder, cases):\n"
          "    return [case | {'output': (folder / 'config.json').read_text()} for case in cases]\n")
    write(folder, "examples/cases.json", json.dumps({"model": "1.2.3", "cases": [{"output": "x\n"}]}))
    write(folder, ".gitignore", "/runs/\n/dist/\n__pycache__/\n")
    write(folder, "docs/ops/changes.md", "## 1.2.3\nNew things.\n\n### Changes\n- One.\n\n### Upgrade\nNone\n")
    weights = hashlib.sha256(b"x\n").hexdigest()
    write(folder, "docs/ops/scores.json", json.dumps({"1.2.3": {"weights": weights, "chrf": SCORES}}))
    commit(folder)

    run = folder / "runs" / "public" / "styles4"
    (run / "ct2" / "eval").mkdir(parents=True)
    torch.save({"tiers": ["public"]}, run / "best.pt")
    for name in release.MODEL_FILES:
        write(run / "ct2", name)
    write(run / "ct2", "eval/summary.json")
    return folder


@pytest.fixture
def target(tmp_path):
    folder = tmp_path / "public"
    folder.mkdir()
    git(folder, "init", "-q")
    return folder


def files(folder):
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file() and ".git" not in p.parts)


def run(source, target, **options):
    return release.release(source, target, source / "runs/public/styles4", source / "dist", **options)


def test_only_the_public_files_are_exported_without_private_parts(source, target):
    run(source, target)
    assert files(target) == [
        ".gitignore", "LICENSE", "MODEL_CARD.md", "NOTICE", "README.md", "docs/modules/data.md",
        "examples/cases.json", "examples/make_cases.py", "examples/standalone.py", "pyproject.toml", "src/envi/a.py", "tests/test_a.py", "testsets/t.csv",
    ]
    assert (target / "docs/modules/data.md").read_bytes() == b"shared\nend\n"


def test_the_model_zip_holds_the_model_its_papers_and_its_example(source, target):
    archive = run(source, target)
    with zipfile.ZipFile(archive) as packed:
        assert sorted(packed.namelist()) == sorted([*release.MODEL_FILES, "LICENSE", "NOTICE", "MODEL_CARD.md", "standalone.py", "cases.json"])


def test_files_gone_from_the_source_are_removed_but_the_history_stays(source, target):
    write(target, "old.py")
    commit(target)
    run(source, target)
    assert not (target / "old.py").exists()
    assert (target / ".git").is_dir()


def refused(source, target, message, **options):
    before = files(target) if target.exists() else []
    with pytest.raises(release.Refused, match=message):
        run(source, target, **options)
    assert (files(target) if target.exists() else []) == before
    assert not (source / "dist" / "model.zip").exists()
    assert not (source / "dist" / "model.onnx.zip").exists()


def test_a_folder_that_is_not_a_repository_is_never_emptied(source, tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    write(plain, "keep.txt")
    refused(source, plain, "git repository")


def test_the_working_repository_and_folders_inside_it_are_refused(source):
    refused(source, source, "outside")
    inner = source / "public"
    inner.mkdir()
    git(inner, "init", "-q")
    refused(source, inner, "outside")


def test_a_clone_of_the_working_repository_is_refused(source, tmp_path):
    clone = tmp_path / "clone"
    git(tmp_path, "clone", "-q", str(source), str(clone))
    refused(source, clone, "private history")


def test_unsaved_work_in_the_public_folder_needs_force(source, target):
    write(target, "notes.txt")
    refused(source, target, "--force")
    run(source, target, force=True)
    assert "notes.txt" not in files(target)


def test_uncommitted_work_is_not_released(source, target):
    write(source, "src/envi/a.py", "changed\n")
    refused(source, target, "commit")


@pytest.mark.parametrize("text", ["C:" + "\\Users\\someone\\x", "a" + "@b.co"])
def test_a_personal_detail_stops_the_release(source, target, text):
    write(source, "README.md", text)
    commit(source)
    refused(source, target, "README.md")


def test_an_unclosed_private_mark_stops_the_release(source, target):
    write(source, "docs/modules/data.md", "<!-- private -->\nsecret\n")
    commit(source)
    refused(source, target, "private")


def test_a_model_that_saw_personal_data_is_refused(source, target):
    torch.save({"tiers": ["personal", "public"]}, source / "runs/public/styles4/best.pt")
    refused(source, target, "personal")


def test_an_export_older_than_its_checkpoint_is_refused(source, target):
    old = (source / "runs/public/styles4/best.pt").stat().st_mtime - 100
    os.utime(source / "runs/public/styles4/ct2/model.bin", (old, old))
    refused(source, target, "export")


def test_files_git_ignores_in_the_public_folder_are_kept(source, target):
    write(target, ".gitignore", "/model/\n")
    write(target, "pkg/old.py")
    commit(target)
    write(target, "model/model.bin", "downloaded\n")
    run(source, target)
    assert (target / "model/model.bin").read_text(encoding="utf-8") == "downloaded\n"
    assert not (target / "pkg").exists()


def test_a_model_that_does_not_reproduce_the_cases_is_refused(source, target):
    write(source / "runs/public/styles4/ct2", "config.json", "another model\n")
    refused(source, target, "make_cases")


def test_cases_made_for_another_version_are_refused(source, target):
    write(source, "pyproject.toml", '[project]\nversion = "1.2.4"\n')
    commit(source)
    refused(source, target, "1.2.4")


def test_the_release_notes_are_written_beside_the_model(source, target):
    run(source, target)
    written = (source / "dist/release-notes.md").read_text(encoding="utf-8")
    assert written.startswith("New things.\n") and "| Dialogue | 40.0 |" in written
    assert "`standalone.py`" in written


def test_scores_not_yet_recorded_are_written_down_for_a_commit(source, target):
    scores_file(source).write_text("{}\n", encoding="utf-8")
    commit(source)
    refused(source, target, "commit")
    assert json.loads(scores_file(source).read_text(encoding="utf-8"))["1.2.3"]["chrf"] == SCORES
    commit(source)
    run(source, target)


def test_a_version_without_notes_is_refused(source, target):
    write(source, "docs/ops/changes.md", "# Changes\n")
    commit(source)
    refused(source, target, "1.2.3")


def test_the_onnx_archive_is_released_beside_the_model(source, target):
    run(source, target)
    assert (source / "dist/model.onnx.zip").is_file()
    written = (source / "dist/release-notes.md").read_text(encoding="utf-8")
    assert "## model.onnx.zip\n`encoder_model.onnx`, `cases.json`" in written
    assert "dialogue 39.5" in written


def test_a_failed_onnx_build_releases_nothing(source, target, monkeypatch):
    def fail(*args):
        raise release.Refused("the export failed")

    monkeypatch.setattr(release, "_build_onnx", fail)
    refused(source, target, "export failed")
