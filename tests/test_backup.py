import zipfile

import pytest

from envi import backup

KEPT = [
    "data/synthetic/deepseek-flash/scenes.jsonl",
    "data/synthetic/stories/scenes.jsonl",
    "data/tokenizer/spm32000.model",
    "data/web/000.domains.txt",
    "runs/baselines/opus/summary.json",
    *(f"runs/public/{run}/{name}" for run in ("base", "styles4")
      for name in ("best.pt", "run.json", "log.jsonl", "ct2/model.bin", "ct2/spm.model")),
]
LEFT_OUT = [
    "data/synthetic/deepseek-flash/backups/scenes.1.jsonl",
    "data/web/000.jsonl",
    "data/dataset/public/train.jsonl",
    "runs/public/base/ct2/eval-neutral/summary.json",
    "runs/public/trial/best.pt",
]
RESUME = [f"runs/public/{run}/checkpoint.pt" for run in ("base", "styles4")]
SECRET = ["AGENTS.local.md", "local.private-terms"]


@pytest.fixture
def root(tmp_path):
    for name in [*KEPT, *LEFT_OUT, *RESUME, *SECRET]:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name, encoding="utf-8")
    return tmp_path


def names(archive):
    with zipfile.ZipFile(archive) as packed:
        return sorted(packed.namelist())


def test_only_what_cannot_be_made_again_is_packed_under_its_own_path(root):
    archive = backup.backup(root)
    assert archive.parent == root / "backup"
    assert names(archive) == sorted(KEPT)
    with zipfile.ZipFile(archive) as packed:
        assert packed.read("data/synthetic/stories/scenes.jsonl") == b"data/synthetic/stories/scenes.jsonl"


def test_checkpoints_and_private_files_are_added_only_when_asked(root):
    assert names(backup.backup(root, full=True)) == sorted([*KEPT, *RESUME])
    assert names(backup.backup(root, with_secrets=True)) == sorted([*KEPT, *SECRET])


def test_an_earlier_backup_is_not_replaced(root):
    first, second = backup.backup(root), backup.backup(root)
    assert first != second and first.is_file() and second.is_file()


@pytest.mark.parametrize("gone", ["runs/public/styles4/best.pt", "data/tokenizer/spm32000.model"])
def test_a_backup_that_would_be_incomplete_is_not_written(root, gone):
    (root / gone).unlink()
    with pytest.raises(backup.Incomplete, match=gone.split("/")[1]):
        backup.backup(root)
    assert not list(root.glob("backup/*"))


def test_a_failure_while_writing_leaves_no_half_archive(root, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(zipfile.ZipFile, "write", fail)
    with pytest.raises(OSError):
        backup.backup(root)
    assert not list(root.glob("backup/*"))
