"""Block personal information, machine paths and secrets from the repository."""

import argparse
import codecs
import getpass
import re
import socket
import subprocess
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

LOCAL_TERMS_FILE = "local.private-terms"
# The copyright holder's name is allowed in these files.
NAME_ALLOWED_FILES = {"LICENSE", "NOTICE"}
# Too common to identify anyone; flagging them would only cause noise.
GENERIC_NAMES = {"admin", "administrator", "localhost", "root", "runner", "user"}
MIN_TERM_LENGTH = 3

PATTERNS = {
    "abs-path": [
        # Windows drive path, including the JSON-escaped form.
        re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:(?:\\{1,2}|/)(?=\w)[^\s\"']*"),
        # Unix home path, not preceded by anything that makes it relative or part of a URL.
        re.compile(r"(?<![\w.~\-/])(?:/[a-z])?/(?:home|Users)/[\w.\-]+"),
        re.compile(r"file:///(?:home|Users)/[\w.\-]+"),
        # Git Bash and WSL spellings of a drive, such as /c/... or /mnt/c/...
        re.compile(r"(?<![\w.~\-/}])(?:/mnt)?/[a-z]/[\w.\-]+/[\w.\-]*"),
    ],
    "email": [re.compile(r"[\w.+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}")],
    "secret": [
        re.compile(r"AKIA[0-9A-Z]{16}"),
        re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
        re.compile(r"hf_[A-Za-z0-9]{30,}"),
        re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_\-]{20,}"),
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    ],
}


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    rule: str
    excerpt: str


def scan_text(text: str, path: str, private_terms: Sequence[str]) -> list[Finding]:
    patterns = [(rule, pattern) for rule, group in PATTERNS.items() for pattern in group]
    if Path(path).name not in NAME_ALLOWED_FILES:
        patterns += [
            # Underscores count as word boundaries, so "name_run" is caught.
            ("private-term", re.compile(rf"(?<![^\W_]){re.escape(term)}(?![^\W_])", re.IGNORECASE))
            for term in private_terms
        ]
    findings = [
        Finding(path, number, rule, match.group())
        for number, line in enumerate(text.splitlines(), start=1)
        for rule, pattern in patterns
        for match in pattern.finditer(line)
    ]
    # Path patterns can overlap; keep one finding per line and rule for paths.
    unique = {(f.line, f.rule, f.excerpt if f.rule != "abs-path" else ""): f for f in findings}
    return list(unique.values())


def _decode(data: bytes) -> str:
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16", errors="replace")
    return data.decode("utf-8", errors="replace")


def scan_paths(paths: Iterable[Path], private_terms: Sequence[str]) -> list[Finding]:
    return [
        finding
        for path in paths
        for finding in scan_text(_decode(path.read_bytes()), path.as_posix(), private_terms)
    ]


def _git(repo_root: Path, *args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=repo_root, check=True, capture_output=True).stdout


def _git_paths(repo_root: Path, *args: str) -> list[str]:
    return [name for name in _git(repo_root, *args).decode("utf-8").split("\0") if name]


def scan_staged(repo_root: Path, private_terms: Sequence[str]) -> list[Finding]:
    """Scan what is about to be committed, which may differ from the working copy."""
    names = _git_paths(repo_root, "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z")
    return [
        finding
        for name in names
        for finding in scan_text(_decode(_git(repo_root, "show", f":{name}")), name, private_terms)
    ]


def local_private_terms(root: Path | None = None) -> list[str]:
    """Terms that identify this user or machine; never stored in tracked files."""
    names = [getpass.getuser(), socket.gethostname()]
    terms = [name for name in names if name.lower() not in GENERIC_NAMES]
    terms_file = (root or Path.cwd()) / LOCAL_TERMS_FILE
    if terms_file.is_file():
        lines = (line.strip() for line in _decode(terms_file.read_bytes()).lstrip("\ufeff").splitlines())
        terms += [line for line in lines if line and not line.startswith("#")]
    return [term for term in terms if len(term) >= MIN_TERM_LENGTH]


def _expand(paths: Iterable[str]) -> list[Path]:
    files = []
    for path in map(Path, paths):
        files += sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    return files


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="envi.hygiene", description=__doc__)
    parser.add_argument("paths", nargs="*", help="files or folders; default: the whole repository")
    parser.add_argument("--staged", action="store_true", help="scan the Git index")
    args = parser.parse_args(argv)

    root = Path.cwd()
    terms = local_private_terms(root)
    if args.staged:
        findings = scan_staged(root, terms)
    elif args.paths:
        findings = scan_paths(_expand(args.paths), terms)
    else:
        names = _git_paths(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
        findings = scan_paths([Path(name) for name in names if Path(name).is_file()], terms)

    # A legacy console encoding must not turn a report into a crash.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    for finding in findings:
        print(f"{finding.path}:{finding.line}: {finding.rule}: {finding.excerpt}")
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
