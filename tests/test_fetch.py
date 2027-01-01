from pathlib import Path

import pytest

from envi.data import fetch


class Fake:
    """Stands in for the download and the extraction."""

    def __init__(self, folder: Path, failures: int = 0):
        self.raw, self.out = folder / "raw", folder / "web"
        self.raw.mkdir()
        self.out.mkdir()
        self.failures = failures
        self.downloaded, self.extracted = [], []

    def download(self, name: str) -> Path:
        self.downloaded.append(name)
        path = self.raw / f"{name}.parquet"
        path.write_bytes(b"data")
        return path

    def extract(self, path: Path) -> bool:
        self.extracted.append(path.stem)
        if self.failures:
            self.failures -= 1
            return False
        (self.out / f"{path.stem}.jsonl").write_text("{}\n")
        return True

    def run(self, numbers, free=10**12):
        fetch.prepare(numbers, self.download, self.extract, self.out, free_bytes=lambda: free)


def test_each_file_is_downloaded_extracted_and_deleted(tmp_path):
    fake = Fake(tmp_path)
    fake.run([1, 2])
    assert fake.extracted == ["000_00001", "000_00002"]
    assert list(fake.raw.iterdir()) == []


def test_finished_files_are_not_downloaded_again(tmp_path):
    fake = Fake(tmp_path)
    (fake.out / "000_00001.jsonl").write_text("{}\n")
    fake.run([1, 2])
    assert fake.downloaded == ["000_00002"]


def test_an_interrupted_extraction_is_tried_again(tmp_path):
    fake = Fake(tmp_path, failures=fetch.ATTEMPTS - 1)
    fake.run([1])
    assert len(fake.extracted) == fetch.ATTEMPTS
    assert (fake.out / "000_00001.jsonl").exists()


def test_a_file_that_keeps_failing_is_kept_and_stops_the_run(tmp_path):
    fake = Fake(tmp_path, failures=99)
    with pytest.raises(SystemExit):
        fake.run([1, 2])
    assert [p.name for p in fake.raw.iterdir()] == ["000_00001.parquet"]
    assert set(fake.downloaded) == {"000_00001"}


def test_nothing_is_downloaded_when_the_disk_is_nearly_full(tmp_path):
    fake = Fake(tmp_path)
    with pytest.raises(SystemExit):
        fake.run([1], free=fetch.MIN_FREE_BYTES - 1)
    assert fake.downloaded == []
