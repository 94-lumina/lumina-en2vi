"""The short commands: a run remembers its settings, and one entry point starts everything."""

import json
import sys

import pytest

from envi import __main__ as cli
from envi.data import build, fetch, stories, styles
from envi.review import __main__ as review
from envi.train import cache, run

FIRST = ["base", "--size", "full", "--epochs", "3", "--batch-tokens", "6000", "--neutral-styles"]


@pytest.fixture
def started(monkeypatch, tmp_path):
    """Run `envi.train.run` without training, keeping what it would have been started with."""
    monkeypatch.chdir(tmp_path)
    calls = []

    def start(run_dir, dataset, tokenizer, config, pairs=None, epochs=None, steps=None, init_from=None,
              hours=None, options=None):
        calls.append(dict(config=config, epochs=epochs, steps=steps, hours=hours, tokenizer=tokenizer.name,
                          dataset=dataset.as_posix()))
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "run.json").write_text(json.dumps({"options": options}), encoding="utf-8")

    monkeypatch.setattr(run, "start", start)
    return calls


def test_the_next_call_of_a_run_needs_only_its_name(started):
    run.main(FIRST + ["--hours", "3"])
    run.main(["base"])
    assert started[1] == {**started[0], "hours": None}
    assert started[1]["config"].neutral_styles and started[1]["config"].batch_tokens == 6000
    assert started[1]["tokenizer"] == "spm32000.model"


def test_a_given_argument_replaces_the_saved_one(started):
    run.main(FIRST)
    run.main(["base", "--steps", "10", "--no-neutral-styles"])
    run.main(["base", "--hours", "2"])
    for call in started[1:]:
        assert (call["epochs"], call["steps"], call["config"].neutral_styles) == (None, 10, False)


@pytest.mark.parametrize("saved", [None, {"steps": 5}])
def test_a_run_without_saved_settings_asks_for_them(started, tmp_path, capsys, saved):
    if saved:
        folder = tmp_path / "runs" / "public" / "base"
        folder.mkdir(parents=True)
        (folder / "run.json").write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(SystemExit):
        run.main(["base"])
    assert "--size" in capsys.readouterr().err and not started


def test_a_run_may_read_another_dataset_and_remembers_it(started):
    run.main(FIRST)
    run.main(["fine", "--size", "full", "--epochs", "1", "--data", "public-styles"])
    run.main(["fine"])
    assert [c["dataset"] for c in started] == ["data/dataset/public", *["data/dataset/public-styles"] * 2]


@pytest.fixture
def invoked(monkeypatch):
    calls = []
    for name, module in (("train", run), ("fetch", fetch), ("build", build), ("cache", cache), ("review", review)):
        monkeypatch.setattr(module, "main", lambda name=name: calls.append((name, sys.argv[1:])))
    for name, module in (("stories", stories), ("styles", styles)):
        monkeypatch.setattr(module, "main", lambda name=name: calls.append((name, sys.argv[1:])))
    monkeypatch.setattr(sys, "argv", ["envi"])
    return calls


def test_one_entry_point_starts_each_tool(invoked):
    cli.main(["train", "base", "--hours", "3"])
    cli.main(["review", "--port", "9000"])
    assert invoked == [("train", ["base", "--hours", "3"]), ("review", ["--port", "9000"])]


def test_the_style_stage_commands_pass_on_their_arguments(invoked):
    cli.main(["stories", "some-folder", "--skip", "47"])
    cli.main(["styles"])
    assert invoked == [("stories", ["some-folder", "--skip", "47"]), ("styles", [])]


def test_prepare_runs_the_three_data_steps_in_order(invoked):
    cli.main(["prepare"])
    assert invoked == [("fetch", ["1", "5"]), ("build", ["public"]), ("cache", ["public", "full"])]


def test_prepare_stops_at_a_failed_step(invoked, monkeypatch):
    def fail():
        raise SystemExit("no web corpus files")

    monkeypatch.setattr(build, "main", fail)
    with pytest.raises(SystemExit):
        cli.main(["prepare"])
    assert [name for name, _ in invoked] == ["fetch"]


def test_an_unknown_command_lists_the_known_ones(invoked, capsys):
    with pytest.raises(SystemExit):
        cli.main(["tran"])
    assert "train" in capsys.readouterr().err and not invoked
