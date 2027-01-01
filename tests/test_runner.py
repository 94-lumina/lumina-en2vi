"""Tests for running a translator over the test sets."""

import csv
import json

import pytest

from envi.eval import runner


def write_set(folder, name, rows):
    with (folder / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "style", "english", "vietnamese"])
        writer.writeheader()
        writer.writerows(rows)


def test_run_scores_every_set_and_keeps_the_outputs(tmp_path):
    sets, out = tmp_path / "sets", tmp_path / "out"
    sets.mkdir()
    write_set(sets, "one", [{"id": "A1", "style": "neutral", "english": "Hello there friend", "vietnamese": "Chào bạn nhé"}])
    write_set(sets, "two", [{"id": "B1", "style": "rough", "english": "Go away right now", "vietnamese": "Cút đi ngay bây giờ"}])
    answers = {"Hello there friend": "Chào bạn nhé", "Go away right now": "Cút đi ngay bây giờ"}

    summary = runner.run(answers.__getitem__, sets, out)

    assert set(summary["sets"]) == {"one", "two"}
    assert summary["sets"]["two"]["chrf"] == pytest.approx(100)
    assert summary["latency_ms"]["p50"] >= 0
    assert summary["latency_ms"]["p95"] >= summary["latency_ms"]["p50"]
    assert json.loads((out / "summary.json").read_text(encoding="utf-8")) == summary
    saved = (out / "one.csv").read_text(encoding="utf-8-sig").splitlines()
    assert saved == ["id,english,reference,output", "A1,Hello there friend,Chào bạn nhé,Chào bạn nhé"]


def test_run_fails_when_there_is_no_test_set(tmp_path):
    with pytest.raises(FileNotFoundError):
        runner.run(str, tmp_path, tmp_path / "out")
