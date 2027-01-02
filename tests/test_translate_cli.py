import pytest

from envi import __main__ as entry
from envi import translate_cli

CUE = "1\r\n00:00:01,000 --> 00:00:02,000\r\nIt\u2019s over.\r\n"


class FakeTranslator:
    def __init__(self, folder, threads=0):
        self.folder, self.threads = folder, threads

    def translate_batch(self, texts, styles=None, previous=None, beam_size=1, glossary=()):
        terms = "".join(f" [{source}={target}]" for source, target in glossary)
        return [f"{(styles or ['neutral'])[0]}/{beam_size}: {text}{terms}" for text in texts]


@pytest.fixture(autouse=True)
def fake_model(monkeypatch, tmp_path):
    monkeypatch.setattr(translate_cli, "Translator", FakeTranslator)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "model").mkdir()


def main(*argv):
    translate_cli.main([*argv, "--model", "model"])


def test_a_sentence_is_translated_and_printed(capsys):
    main("Come here.", "--style", "casual", "--beam", "4")
    assert capsys.readouterr().out == "casual/4: Come here.\n"


def test_a_subtitle_file_is_written_beside_the_source(tmp_path):
    (tmp_path / "ep1.en.srt").write_bytes(b"\xef\xbb\xbf" + CUE.encode("utf-8"))
    main("ep1.en.srt")
    written = (tmp_path / "ep1.vi.srt").read_bytes()
    assert written.startswith(b"\xef\xbb\xbf1\r\n00:00:01,000 --> 00:00:02,000\r\n")
    assert "neutral/1: It\u2019s over.".encode() in written


def test_an_older_windows_encoding_is_read(tmp_path):
    (tmp_path / "old.srt").write_bytes(CUE.encode("cp1252"))
    main("old.srt", "--output", "out.srt")
    assert "It\u2019s over." in (tmp_path / "out.srt").read_text(encoding="utf-8-sig")


def test_an_existing_file_is_not_replaced_without_force(tmp_path, capsys):
    (tmp_path / "a.srt").write_text(CUE, encoding="utf-8")
    (tmp_path / "a.vi.srt").write_text("mine", encoding="utf-8")
    with pytest.raises(SystemExit):
        main("a.srt")
    assert "--force" in capsys.readouterr().err
    assert (tmp_path / "a.vi.srt").read_text(encoding="utf-8") == "mine"
    main("a.srt", "--force")
    assert "neutral" in (tmp_path / "a.vi.srt").read_text(encoding="utf-8-sig")


def test_the_source_file_is_never_overwritten(tmp_path):
    (tmp_path / "a.srt").write_text(CUE, encoding="utf-8")
    with pytest.raises(SystemExit):
        main("a.srt", "--output", "a.srt", "--force")


@pytest.mark.parametrize("argv", [["gone.srt"], ["Hi.", "--style", "loud"]])
def test_a_wrong_call_says_what_is_wrong(argv, capsys):
    with pytest.raises(SystemExit):
        main(*argv)
    assert capsys.readouterr().err


def test_a_missing_model_is_reported(capsys):
    with pytest.raises(SystemExit):
        translate_cli.main(["Hi.", "--model", "nowhere"])
    assert "nowhere" in capsys.readouterr().err


def test_the_entry_point_knows_the_command(monkeypatch):
    calls = []
    monkeypatch.setattr(translate_cli, "main", lambda: calls.append(True))
    monkeypatch.setattr("sys.argv", ["envi"])
    entry.main(["translate", "Hi."])
    assert calls == [True]


@pytest.mark.parametrize(
    "folders, expected",
    [
        (["model", "runs/public/styles5/ct2"], "model"),
        (["runs/public/styles5/ct2"], "runs/public/styles5/ct2"),
        ([], "model"),
    ],
)
def test_the_downloaded_model_folder_comes_before_a_local_run(tmp_path, folders, expected):
    (tmp_path / "model").rmdir()  # made by the fixture
    for folder in folders:
        (tmp_path / folder).mkdir(parents=True)
    assert translate_cli.default_model().as_posix() == expected


def test_the_glossary_file_reaches_the_translator(tmp_path, capsys):
    (tmp_path / "terms.txt").write_text("Warden = Người Canh Ải\n", encoding="utf-8")
    main("Hi.", "--glossary", "terms.txt")
    assert capsys.readouterr().out == "neutral/1: Hi. [Warden=Người Canh Ải]\n"


@pytest.mark.parametrize("content", [None, "Warden\n"])
def test_a_missing_or_bad_glossary_is_reported(tmp_path, capsys, content):
    if content:
        (tmp_path / "terms.txt").write_text(content, encoding="utf-8")
    with pytest.raises(SystemExit):
        main("Hi.", "--glossary", "terms.txt")
    assert "terms.txt" in capsys.readouterr().err
