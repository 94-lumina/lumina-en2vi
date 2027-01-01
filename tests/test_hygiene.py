"""Tests for the repository hygiene check.

Sensitive-looking samples are assembled at run time so this file passes its own scan.
"""

import io
import subprocess
import sys

import pytest

from envi import hygiene

BS = "\\"
AT = "@"
TERMS = ["zedfox"]


def rules(text, path="notes.md", terms=TERMS):
    return [finding.rule for finding in hygiene.scan_text(text, path, terms)]


@pytest.mark.parametrize(
    "text",
    [
        "open C:" + BS + "work" + BS + "a.txt",
        "open d:" + "/work/a.txt",
        '{"dir": "C:' + BS * 2 + "work" + BS * 2 + 'a"}',
        "cache = /ho" + "me/sample/.cache",
        "see (/Us" + "ers/sample/data)",
        "see /c/Us" + "ers/sample/data",
        "file:///ho" + "me/sample/x",
    ],
)
def test_finds_absolute_paths(text):
    assert rules(text) == ["abs-path"]


@pytest.mark.parametrize(
    "text",
    [
        "see docs/modules/data.md",
        "https://example.org/ho" + "me/page",
        "https://example.org/Us" + "ers/guide",
        "docs/Us" + "ers/guide.md",
        "Note:" + BS + "n next",
        "time 10:30 and ratio a : b",
    ],
)
def test_ignores_relative_paths_and_urls(text):
    assert rules(text) == []


def test_finds_email_and_secrets():
    assert rules("mail someone" + AT + "example.com") == ["email"]
    assert rules("key = " + "hf_" + "a1" * 17) == ["secret"]
    assert rules("-----BEGIN " + "RSA PRIVATE KEY-----") == ["secret"]
    assert rules("@pytest.mark.parametrize") == []


@pytest.mark.parametrize("text", ["by ZedFox today", "run_zedfox_01", "(zedfox)"])
def test_finds_private_term_as_whole_word(text):
    assert rules(text) == ["private-term"]


def test_ignores_private_term_inside_longer_word():
    assert rules("the zedfoxes ran") == []


def test_license_files_skip_only_the_private_term_rule():
    text = "Copyright zedfox someone" + AT + "example.com"
    assert rules(text, path="LICENSE") == ["email"]
    assert rules(text, path="NOTICE") == ["email"]


def test_reports_path_and_line():
    finding = hygiene.scan_text("ok\nzedfox", "a.md", TERMS)[0]
    assert (finding.path, finding.line, finding.excerpt) == ("a.md", 2, "zedfox")


def test_scans_binary_and_utf16_files(tmp_path):
    binary = tmp_path / "blob.dat"
    binary.write_bytes(b"\x00\xff\xfe\x81 data")
    wide = tmp_path / "wide.txt"
    wide.write_text("by zedfox", encoding="utf-16")

    findings = hygiene.scan_paths([binary, wide], TERMS)

    assert [finding.rule for finding in findings] == ["private-term"]


def test_local_private_terms_reads_user_host_and_local_file(tmp_path, monkeypatch):
    monkeypatch.setattr(hygiene.getpass, "getuser", lambda: "zedfox")
    monkeypatch.setattr(hygiene.socket, "gethostname", lambda: "quartz-box")
    (tmp_path / "local.private-terms").write_text("# comment\nAcme Corp\n\n")

    assert hygiene.local_private_terms(tmp_path) == ["zedfox", "quartz-box", "Acme Corp"]


def test_local_private_terms_skips_generic_names(tmp_path, monkeypatch):
    monkeypatch.setattr(hygiene.getpass, "getuser", lambda: "root")
    monkeypatch.setattr(hygiene.socket, "gethostname", lambda: "localhost")

    assert hygiene.local_private_terms(tmp_path) == []


def git(root, *args):
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q")
    return tmp_path


def test_scan_staged_reads_the_index_not_the_working_copy(repo):
    note = repo / "ghi chú.md"
    note.write_text("by zedfox", encoding="utf-8")
    git(repo, "add", ".")
    note.write_text("clean", encoding="utf-8")

    findings = hygiene.scan_staged(repo, TERMS)

    assert [(finding.path, finding.rule) for finding in findings] == [("ghi chú.md", "private-term")]


def test_main_scans_untracked_but_not_ignored_files(repo, monkeypatch, capsys):
    monkeypatch.chdir(repo)
    monkeypatch.setattr(hygiene, "local_private_terms", lambda root=None: TERMS)
    (repo / ".gitignore").write_text("data/\n")
    (repo / "data").mkdir()
    (repo / "data" / "raw.txt").write_text("zedfox")

    assert hygiene.main([]) == 0

    (repo / "new.txt").write_text("zedfox")

    assert hygiene.main([]) == 1
    assert "new.txt:1: private-term" in capsys.readouterr().out


def test_main_scans_a_given_folder_recursively(tmp_path, monkeypatch):
    monkeypatch.setattr(hygiene, "local_private_terms", lambda root=None: TERMS)
    (tmp_path / "release" / "sub").mkdir(parents=True)
    (tmp_path / "release" / "sub" / "card.md").write_text("zedfox")

    assert hygiene.main([str(tmp_path / "release")]) == 1


@pytest.mark.parametrize("text", ["cd /d" + "/Work/project", "cd /mnt" + "/c" + "/Work/project"])
def test_finds_git_bash_and_wsl_drive_paths(text):
    assert rules(text) == ["abs-path"]


def test_main_reports_on_a_console_that_cannot_encode_vietnamese(tmp_path, monkeypatch):
    monkeypatch.setattr(hygiene, "local_private_terms", lambda root=None: ["Nguyễn"])
    (tmp_path / "a.md").write_text("Nguyễn", encoding="utf-8")
    console = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", console)

    assert hygiene.main([str(tmp_path / "a.md")]) == 1
