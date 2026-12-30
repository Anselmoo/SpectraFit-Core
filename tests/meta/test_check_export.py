"""Tests of scripts/check_export.py: each kind of private content is refused, by a planted case.

What looks like a credential, a home path or a log is put together here at run time, so that this
file is not a finding itself. The private words are made up.
"""

from __future__ import annotations

import bz2
import gzip
import hashlib
import io
import json
import lzma
import subprocess
import sys
import tarfile
import zipfile
import zlib
from pathlib import Path
from typing import NamedTuple
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import check_export as ce
from publish_exclusions import git_paths, is_published

IDENTITY = "bot[bot] <1+bot[bot]@users.example>"
SETTINGS = rf"""
identity = "{IDENTITY}"
wheel_prefix = "python/"
[patterns]
host = ['(?i)\bgit\.inner\.example\b', '\bbigbox\b']
reference = ['\bTICKET-\d+', '(?<!\w)#\d\d\b']
repository = ['\bhidden-project\b']
program = ['\bSpectroPro\b']
"""
HOME = "/ho" + "me/ada/x"
STAMP = "2026-01-02" + "T03:04:05Z"
SECRETS = {
    "private key": "-----BEGIN RSA " + "PRIVATE KEY-----",
    "github": "gh" + "p_" + "a1B2" * 9,
    "github fine": "github" + "_pat_" + "a1B2" * 9,
    "gitlab": "gl" + "pat-" + "a1B2" * 5,
    "aws": "AK" + "IA" + "ABCD" * 4,
    "google": "AI" + "za" + "a1B2" * 9,
    "slack": "xo" + "xb-" + "a1B2" * 4,
    "assistant": "s" + "k-ant-" + "a1B2" * 6,
    "pypi": "py" + "pi-" + "a1B2" * 9,
    "npm": "np" + "m_" + "a1B2" * 9,
    "jwt": "ey" + "J" + "a1B2" * 4 + ".ey" + "J" + "a1B2" * 4,
    "header": "Authori" + "zation: Bea" + "rer " + "a1B2" * 5,
    "url": "https://ada:" + "a1B2" + "@example.org/x",
    "user of a url": "https://" + "a1B2" * 4 + "@example.org/x",
    "pgp": "-----BEGIN PGP " + "PRIVATE KEY BLOCK-----",
    "npmrc": "//registry.example/:_auth" + "Token=" + "a1B2" * 3,
    "payments": "sk" + "_live_" + "a1B2" * 5,
    "web hook": "https://hooks.sl" + "ack.com/services/T01/B01/" + "a1B2" * 5,
    "netrc": "mach" + "ine example.org login ada password " + "a1B2" * 3,
    "registry login": '{"au' + 'th": "' + "a1B2" * 5 + '=="}',
    "header of a forge": "curl --header 'PRIVATE" + "-TOKEN: " + "a1B2" * 3 + "'",
}
PLANTED = [
    *(("credential", text) for text in SECRETS.values()),
    ("assigned-secret", "pass" + 'word = "' + "a1B2" * 4 + '"'),
    ("assigned-secret", "SECRET" + '_KEY = "' + "a1B2" * 4 + '"'),
    ("assigned-secret", "<pass" + "word>" + "a1B2" * 3 + "</password>"),
    ("assigned-secret", "tool --to" + "ken " + "a1B2" * 3),
    ("host", "see https://GIT.inner.example/x"),
    ("host", "ran on bigbox"),
    ("host", "10." + "1.2.3"),
    ("host", "192." + "168.2.3"),
    ("host", "172." + "31.2.3"),
    ("reference", "since TICKET-7"),
    ("repository", "as in hidden-project"),
    ("program", "exported from SpectroPro"),
    ("home-path", HOME),
    ("home-path", "/Us" + "ers/ada"),
    ("home-path", "C:" + "\\Users\\ada"),
    ("session-link", "https://claude" + ".ai/code/x"),
    ("session-link", "https://chat" + "gpt.com/c/x"),
    ("session-link", "session" + "_0" + "a1B2" * 5),
    ("log", '{"session' + 'Id": 1}'),
    ("log", '{"a": "{\\"tool_use' + '_id\\": 1}"}'),
    ("log", '{"type": "tool' + '_use", "name": "x"}'),
    ("log", "commit " + "0a" * 20 + "\nAuthor: A"),
    ("log", "Script " + "started on 2026-01-02 03:04"),
    ("log", "Running with " + "gitlab-runner 1.2"),
    ("log", "##[" + "group]Run x"),
    ("log", "ada@box" + ":~/x$ ls"),
    ("log", "(env) [ada@box" + " x]$ ls"),
]


@pytest.fixture
def settings() -> ce.Settings:
    return ce.load_settings(SETTINGS)


def _sha(content: str) -> str:
    return hashlib.sha256(content.encode()).hexdigest()


def _entry(kind: str, files: dict[str, tuple[int, str]]) -> str:
    """An exception for ``kind``: by path the number and the text whose SHA-256 it has."""
    lines = "".join(
        f'{json.dumps(path)} = {{ count = {count}, sha256 = "{_sha(text)}" }}\n'
        for path, (count, text) in files.items()
    )
    return f'\n[[allow]]\nkind = "{kind}"\nreason = "r"\n[allow.files]\n{lines}'


def _allowing(kind: str, files: dict[str, tuple[int, str]]) -> ce.Settings:
    return ce.load_settings(SETTINGS + _entry(kind, files))


def _listed(*new: str, **approved: str) -> ce.FileList:
    """A list with the content of each approved file."""
    return ce.FileList({path: _sha(text) for path, text in approved.items()}, frozenset(new), None)


def _check(
    files: dict[str, bytes],
    settings: ce.Settings,
    listed: ce.FileList | None = None,
) -> list[tuple[str, str, int]]:
    """Kind, path and line of each finding in a folder or an archive."""
    named, package = ce.as_in_repository(files, settings.wheel_prefix)
    return [finding[:3] for finding in ce.check(named, settings, listed, package)]


def _png(*chunks: tuple[bytes, bytes]) -> bytes:
    body = b"".join(
        len(data).to_bytes(4) + kind + data + zlib.crc32(kind + data).to_bytes(4)
        for kind, data in [*chunks, (b"IEND", b"")]
    )
    return b"\x89PNG\r\n\x1a\n" + body


def _pdf(content: bytes) -> bytes:
    return b"%PDF-1.4\n\nstream\n" + zlib.compress(content) + b"\nendstream\n"


# --- content ------------------------------------------------------------------


@pytest.mark.parametrize(("kind", "text"), PLANTED)
def test_planted_content_is_found_at_its_line_and_not_shown(
    settings: ce.Settings,
    kind: str,
    text: str,
) -> None:
    findings = _check({"a.txt": f"first\n{text}\nlast\n".encode()}, settings)
    assert findings == [(kind, "a.txt", 2)]
    assert text not in ce.report(ce.check({"a.txt": text.encode()}, settings))


@pytest.mark.parametrize(
    "text",
    [
        "/ho" + "me/runner/work and /Us" + "ers/runner/work and /usr/home",
        "version 10.1.2, 1.10.1.2.3, 172.32.0.1, 192.169.0.1",
        "https://example.org:8000/a@b and git@github.com:a/b.git",
        "the program ghp-import, a password = '${SECRET}'",
        "Authorization: Bearer ${GITHUB_TOKEN}",
        f"{STAMP} one stamp\n{STAMP} is no log\n",
        "prespectropro, TICKET-, #" + "1234",
        "PRIVATE-TOKEN: $TOKEN, PRIVATE-TOKEN: <token>, PRIVATE-TOKEN: your-token-here",
        "_authToken=${NPM_TOKEN}, https://${USER}@example.org, ssh://git@example.org",
        "token = compute_the_token",
        "tool --token $TOKEN --password=<password> --token=your-token-of-the-forge --secret-file a",
        "<token>${THE_TOKEN}</token>, machine %s login ci password %s, machine learning",
        '{"type": "text"}, commit ' + "0a" * 20 + ", the runner gitlab-runner, ##[ x",
    ],
)
def test_what_only_looks_private_passes(settings: ce.Settings, text: str) -> None:
    assert _check({"a.txt": text.encode()}, settings) == []


CONFIG = ("a.yml", "a.sh", "a.toml", ".env.example", "a.ini", "Dockerfile", "x/.settings")


@pytest.mark.parametrize("path", CONFIG)
@pytest.mark.parametrize(
    "line",
    ["PASSWORD: {}", "export API_KEY={}", "db_pass = {}", "  my-token: '{}'", "A_SECRET={} run"],
)
def test_a_secret_of_a_configuration_needs_no_quotes(
    settings: ce.Settings,
    path: str,
    line: str,
) -> None:
    for secret in ("hunt" + "42", "p(a*ss;" + "w#rd,1&"):
        found = _check({path: f"x\n{line.format(secret)}\n".encode()}, settings)
        assert found == [("assigned-secret", path, 2)]


@pytest.mark.parametrize("path", CONFIG)
@pytest.mark.parametrize(
    "value",
    [
        "$X",
        "${X}",
        "$(cat x)",
        '"$X"',
        "",
        '""',
        "<token>",
        "your-token",
        "xxxxxxxx",
        "********",
        "changeme",
        "placeholder",
        "example",
        "null",
        "inherit",
        "write",
        "...",
        "{{ secret }}",
    ],
)
def test_a_variable_or_a_placeholder_is_no_secret(
    settings: ce.Settings,
    path: str,
    value: str,
) -> None:
    text = f"TOKEN: {value}\nexport TOKEN={value}\nnext: something_else\n"
    assert _check({path: text.encode()}, settings) == []


@pytest.mark.parametrize(
    "line",
    [
        "{} x",
        "[{}] x",
        '{{"timestamp":"{}"}}',
        '{{"ts": "{}"}}',
        "INFO: {} x",
        "- {} x",
        '{{"hook": "h", "a": {{"at": "{}"}}}}',
        '      "timestamp": "{}",',
        "[4711] {} x",
        "\x1b[2m{}\x1b[0m x",
        "4711 {} x",
        '1.2.3.4 - - [02/Jan/2026:03:04:05 +0000] "GET /"',
    ],
)
@pytest.mark.parametrize(("count", "refused"), [(0, False), (2, False), (3, True), (4, True)])
def test_three_stamped_lines_are_a_log(
    settings: ce.Settings,
    line: str,
    count: int,
    refused: bool,
) -> None:
    text = "head\n" + (line.format(STAMP) + "\n") * count
    assert _check({"a.txt": text.encode()}, settings) == [("log", "a.txt", 2)] * refused


@pytest.mark.parametrize("stamp", ["03:04:05", "Jan  2 03:04:05"])
def test_other_time_stamps_are_a_log_too(settings: ce.Settings, stamp: str) -> None:
    text = f"{stamp} x\n" * 3
    assert _check({"a.txt": text.encode()}, settings) == [("log", "a.txt", 1)]


HOOK_LOGS = {
    "decisions": '{"timestamp":"%s","hook":"h","event":"E","status":"pass","duration_ms":2}',
    "errors": '{"hook":"h","status":"fail","exit_code":1,"error_message":"m","timestamp":"%s"}',
    "validation": '{"rule":{"name":"r"},"ok":true,"at":"%s"}',
    "violations": "[%s] [h] VIOLATION: Exit code: 1",
}


@pytest.mark.parametrize("line", HOOK_LOGS.values(), ids=HOOK_LOGS)
@pytest.mark.parametrize("path", ["docs/notes.md", "docs/notes.txt", "a.py"])
def test_a_log_of_the_hooks_is_found_under_a_harmless_name(
    settings: ce.Settings,
    path: str,
    line: str,
) -> None:
    text = f"{line % STAMP}\n" * 3
    assert _check({path: text.encode()}, settings) == [("log", path, 1)]


PYTEST = (
    "=========== test session starts ===========\n"
    "platform linux -- Python 3.13.1, pytest-9.0.0\n"
    "rootdir: /x\n"
    "collected 2 items\n"
    "tests/test_a.py ..          [100%]\n"
    "=========== 2 passed in 0.12s ===========\n"
)
CARGO = (
    "   Compiling a v0.1.0\n"
    "    Finished `test` profile in 1.2s\n"
    "running 1 test\n"
    "test a::b ... ok\n"
    "test result: ok. 1 passed; 0 failed\n"
)


TRACEBACK = (
    "Traceback (most recent " + "call last):\n"
    '  File "/x/a.py", line 3, in <module>\n'
    "    f()\n"
    '  File "/x/a.py", line 1, in f\n'
)
OUTPUTS = {
    "pytest": PYTEST,
    "cargo": CARGO,
    "traceback": TRACEBACK.replace("    f()\n", ""),
    "frames": "    at f (/x/a.js:1:2)\n    at node:internal/a:3:4\n    at [eval]:1:7\n",
    "compiler": "a.c:1:2: error: x\nb/c.py:3:4: note: y\nb.c:10:2: warning: z\n",
    "diagnostics": "  --> src/a.rs:1:2\n --> b.py:3:4\n   --> c.py:5:6\n",
    "logging": "INFO:root:one\nWARNING:a.b:two\nERROR:root:three\n",
    "prompts": "❯ ls\nPS C:\\x> dir\nbash-5.2$ pwd\n",
    "conversation": "Human: a\n**Assistant:** b\n> User: c\n",
}


@pytest.mark.parametrize("text", OUTPUTS.values(), ids=OUTPUTS)
def test_output_of_a_tool_is_a_log_except_for_a_sample_on_a_page(
    settings: ce.Settings,
    text: str,
) -> None:
    lines = text.splitlines(keepends=True)
    files = {
        "two.txt": "".join(lines[:2]).encode(),
        "three.txt": "".join(lines[:3]).encode(),
        "sample.md": f"# Page\n{text}".encode(),
        "nineteen.md": lines[2].encode() * (ce.PAGE_LINES - 1),
        "twenty.md": b"# Page\n" + lines[2].encode() * ce.PAGE_LINES,
    }
    assert _check(files, settings) == [("log", "three.txt", 1), ("log", "twenty.md", 2)]


@pytest.mark.parametrize("encoding", ["utf-16-le", "utf-16-be", "utf-32-le", "utf-32-be", "utf-32"])
def test_wide_text_is_read_without_a_mark_too(settings: ce.Settings, encoding: str) -> None:
    text = f"first\nran on {HOME} #{12}\n"
    assert _check({"a.txt": text.encode(encoding)}, settings) == [
        ("home-path", "a.txt", 2),
        ("reference", "a.txt", 2),
    ]


@pytest.mark.parametrize("end", ["\n", "\r\n", "\r"])
def test_every_end_of_a_line_counts(settings: ce.Settings, end: str) -> None:
    text = end.join(["first", f"{STAMP} x", f"{STAMP} x", f"{STAMP} x", HOME])
    assert _check({"a.txt": text.encode()}, settings) == [
        ("home-path", "a.txt", 5),
        ("log", "a.txt", 2),
    ]


def test_utf_16_and_binary_files_are_read(settings: ce.Settings) -> None:
    files = {"a.txt": f"x\n{HOME}".encode("utf-16"), "b.so": b"\0\1" + HOME.encode() + b"\0#12 "}
    assert _check(files, settings) == [("home-path", "a.txt", 2), ("home-path", "b.so", 1)]


def _zip() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as packed:
        packed.writestr("a", "x")
    return buffer.getvalue()


@pytest.mark.parametrize(
    "data",
    [_zip(), gzip.compress(b"x"), lzma.compress(b"x"), bz2.compress(b"x")],
    ids=["zip", "gzip", "xz", "bzip2"],
)
def test_a_packed_file_is_refused(settings: ce.Settings, data: bytes) -> None:
    assert _check({"a.bin": data}, settings) == [("archive", "a.bin", 0)]


# --- names --------------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "a.log",
        "A.LOG",
        "a.log.1",
        "a.jsonl",
        "a.out",
        "a.json.bak-2026-01-02",
        "a.pid",
        "x/settings.local.json",
        "x/violations-blocked.txt",
        "logs/a.txt",
        "x/logs/a.txt",
        "x/.pytest_logs/a.txt",
        "test-results/a.txt",
        "vibe-sessions/a.txt",
        "x/transcripts/a.txt",
        "transcript-1.md",
        "log/a.txt",
        "log.txt",
        "x/build_log.txt",
        "x/run-logs.txt",
        "a.err",
        "a.stderr",
        "a.stdout",
        "a.ndjson",
        ".bash_history",
        "x/.python_history",
        "x/.viminfo",
    ],
)
def test_a_log_is_refused_by_its_name(settings: ce.Settings, path: str) -> None:
    assert _check({path: b"harmless\n"}, settings) == [("log", path, 0)]


@pytest.mark.parametrize(
    "path",
    ["logs.md", "catalogs/a.txt", "a.output", "log.py", "local.json", "catalog.txt", "history.md"],
)
def test_a_name_like_that_of_a_log_passes(settings: ce.Settings, path: str) -> None:
    assert _check({path: b"harmless\n"}, settings) == []


@pytest.mark.parametrize(
    "path",
    [
        ".env",
        "a/.env.local",
        ".env.production",
        "a/.netrc",
        ".npmrc",
        "x/.pypirc",
        "credentials.json",
        "a/id_ed25519",
        "id_rsa",
        "a/server.pem",
        "a.key",
        "a.ppk",
        "a.kdbx",
    ],
)
def test_a_file_made_for_a_credential_is_refused(settings: ce.Settings, path: str) -> None:
    assert ("credential", path, 0) in _check({path: b""}, settings)


@pytest.mark.parametrize("path", [".env.example", "environment", "a.pub", "keys.md"])
def test_a_name_like_that_of_a_credential_passes(settings: ce.Settings, path: str) -> None:
    assert _check({path: b""}, settings) == []


def test_a_name_cannot_write_to_the_terminal(settings: ce.Settings) -> None:
    """Such characters could clear the line of a finding, or stand for another name."""
    findings = _check({"a\x1b[2K\r\u202eb\udcff": b""}, settings, _listed())
    assert findings == [("unlisted", "a\\x1b[2K\\r\\u202eb\\udcff", 0)]


def test_a_private_word_in_a_name_is_refused_and_not_shown(settings: ce.Settings) -> None:
    secret = SECRETS["github"]
    findings = _check(
        {"docs/hidden-project.md": b"on bigbox", f"docs/{secret}.md": b""},
        settings,
    )
    assert findings == [
        ("credential", "docs/***.md", 0),
        ("host", "docs/***.md", 1),
        ("repository", "docs/***.md", 0),
    ]


# --- metadata -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "data", "line"),
    [
        ("a.png", _png((b"tEXt", b"Author\0Ada")), 3),
        ("a.png", _png((b"zTXt", b"Creation Time\0\0" + zlib.compress(b"x"))), 3),
        ("a.png", _png((b"tEXt", b"CreationDate\0x")), 3),
        ("a.png", _png((b"tEXt", b"Copyright\0Ada")), 3),
        ("a.jpg", b"\xff\xd8\xff\xe1\0\x10Exif\0\0MM", 1),
        ("a.jpg", b"\xff\xd8\xff\xe1\n<x xmp:CreateDate='2026'>", 2),
        ("a.svg", b'<svg>\n<x xmp:ModifyDate = "2026"/>', 2),
        ("a.png", _png((b"tIME", b"\x07\xe9\1\1\1\1\1")), 3),
        ("a.png", _png((b"eXIf", b"MM")), 3),
        ("a.png", _png((b"iTXt", b"XML:com.adobe.xmp\0\0\0\0\0<dc:creator>")), 3),
        ("a.pdf", b"%PDF-1.4\n/CreationDate (D:2026)", 2),
        ("a.pdf", b"%PDF-1.4\n/Author <FEFF>", 2),
        ("a.pdf", _pdf(b"\n\n/Author (Ada)"), 3),
        ("a.svg", b"<svg>\n<dc:date>2026</dc:date>", 2),
        ("a.ipynb", b'{\n"authors": [1]}', 2),
        ("a.ipynb", b'{\n"iopub.execute_input": "2026"}', 2),
    ],
)
def test_author_and_date_of_a_file_are_found(
    settings: ce.Settings,
    path: str,
    data: bytes,
    line: int,
) -> None:
    assert set(_check({path: data}, settings)) == {("metadata", path, line)}


def test_packed_text_of_a_picture_and_a_pdf_is_read(settings: ce.Settings) -> None:
    comment = b"Comment\0\0" + zlib.compress(HOME.encode())
    files = {"a.pdf": _pdf(HOME.encode()), "a.png": _png((b"zTXt", comment))}
    assert _check(files, settings) == [("home-path", "a.pdf", 3), ("home-path", "a.png", 3)]


def test_every_stream_of_a_pdf_is_read_also_a_cut_off_one(settings: ce.Settings) -> None:
    data = _pdf(b"clean") + _pdf(HOME.encode()) + _pdf(b"on bigbox").removesuffix(b"\nendstream\n")
    assert _check({"a.pdf": data}, settings) == [("home-path", "a.pdf", 8), ("host", "a.pdf", 13)]


def test_a_picture_without_author_and_date_passes(settings: ce.Settings) -> None:
    files = {"a.png": _png((b"tEXt", b"Software\0Plotter")), "a.pdf": b"%PDF-1.4\n/Producer (P)"}
    assert _check(files, settings) == []


# --- allowances and the list --------------------------------------------------


def test_an_allowance_counts_for_its_kind_and_file_only() -> None:
    allowing = _allowing("program", {"a.md": (1, "SpectroPro")})
    text = b"SpectroPro on bigbox"
    assert _check({"a.md": text, "b.md": text}, allowing) == [
        ("host", "a.md", 1),
        ("host", "b.md", 1),
        ("program", "b.md", 1),
    ]


TWICE = "SpectroPro\0SpectroPro"
"""What an exception for two such words has the SHA-256 of."""


@pytest.mark.parametrize(
    ("text", "lines"),
    [
        ("SpectroPro", [1]),
        ("nothing", []),
        (None, []),
        ("SpectroPro SpectroPro\nSpectroPro", [1, 2]),
        ("SpectroPro\nSpectroPro", None),
        ("other text, SpectroPro SpectroPro", None),
    ],
)
def test_an_allowance_counts_for_its_number_only(text: str | None, lines: list[int] | None) -> None:
    """With another number the findings themselves are reported too. ``None`` stands for a match."""
    files = {} if text is None else {"a.md": text.encode()}
    note = f"program: expected 2, found {(text or '').count('SpectroPro')}"
    assert ce.check(files, _allowing("program", {"a.md": (2, TWICE)})) == (
        []
        if lines is None
        else [("allowance", "a.md", 0, note), *(("program", "a.md", line, "") for line in lines)]
    )


def test_an_allowance_does_not_take_another_word_of_the_same_number() -> None:
    allowing = _allowing("reference", {"a.md": (2, "TICKET-1\0TICKET-2")})
    assert ce.check({"a.md": b"TICKET-2, TICKET-1"}, allowing) == []
    assert ce.check({"a.md": b"TICKET-1, TICKET-3"}, allowing) == [
        ("allowance", "a.md", 0, "reference: expected 2, found 2 with other content"),
        ("reference", "a.md", 1, ""),
    ]


FIRST_PARTS = {
    "assigned-secret": ("pass" + 'word = "' + "a1B2" * 4 + '"', "\n"),
    "credential": ("-----BEGIN " + "PRIVATE KEY-----\n", "key\n"),
    "home-path": (HOME, "/of-another-file"),
    "host": ("10." + "1.2.3", "/x"),
    "log": (f"{STAMP} x\n" * 3, "text\n"),
    "session-link": ("https://claude" + ".ai/code/", "x"),
}


@pytest.mark.parametrize("kind", FIRST_PARTS)
def test_an_allowance_where_a_pattern_shows_only_a_part_is_for_the_whole_file(kind: str) -> None:
    """The found text ends before what is private, so the rest of the file has to stay as it was."""
    text, more = FIRST_PARTS[kind]
    count = 3 if kind == "log" else 1
    allowing = _allowing(kind, {"a.md": (count, text)})
    assert _check({"a.md": text.encode()}, allowing) == []
    assert _check({"a.md": (text + more).encode()}, allowing) == [
        ("allowance", "a.md", 0),
        (kind, "a.md", 1),
    ]


def test_the_report_of_an_allowance_has_the_numbers_and_not_the_text() -> None:
    findings = ce.check({"a.md": b"SpectroPro"}, _allowing("program", {"a.md": (2, TWICE)}))
    assert ce.report(findings).splitlines() == [
        "  allowance: a.md (program: expected 2, found 1)",
        "  program: a.md:1",
        "check_export: 2 finding(s): allowance 1, program 1",
    ]


def test_an_allowance_for_a_log_counts_its_lines() -> None:
    log = f"{STAMP} x\n"
    allowing = _allowing("log", {"a.md": (3, log * 3)})
    assert _check({"a.md": log.encode() * 3}, allowing) == []
    assert ce.check({"a.md": log.encode() * 4}, allowing)[0].note == "log: expected 3, found 4"


def test_a_file_has_to_be_listed_and_approved(settings: ce.Settings) -> None:
    listed = _listed("b", a="", gone="")
    assert _check({"a": b"", "b": b"", "c": b"", "d\nx": b""}, settings, listed) == [
        ("unapproved", "b", 0),
        ("unlisted", "c", 0),
        ("unlisted", "d\\nx", 0),
    ]


def test_an_approved_file_may_change_as_long_as_nothing_is_found_in_it(
    settings: ce.Settings,
) -> None:
    listed = _listed(a="one\n")
    assert ce.check({"a": b"other\n"}, settings, listed) == []
    findings = ce.check({"a": b"other\nran on bigbox\n"}, settings, listed)
    assert [(kind, line) for kind, _, line, _ in findings] == [("host", 2)]


def test_an_exception_ends_with_the_content_of_an_approved_file() -> None:
    allowing = _allowing("host", {"a": (1, "on bigbox\n")})
    listed = _listed(a="on bigbox\n")
    assert ce.check({"a": b"on bigbox\n"}, allowing, listed) == []
    kinds = {kind for kind, *_ in ce.check({"a": b"on bigbox, later\n"}, allowing, listed)}
    assert kinds == {"allowance", "host"}


COMMIT = "0a" * 20


def test_the_list_is_read_as_it_is_written() -> None:
    listed = ce.FileList({"a b": _sha("x"), "é": _sha("y")}, frozenset({"c", "d"}), COMMIT)
    assert ce.load_list(ce.write_list(listed)) == listed
    assert ce.load_list(ce.write_list(ce.FileList({}, frozenset(), None))) == ({}, set(), None)


def test_updating_the_list_approves_nothing_and_keeps_what_was_approved() -> None:
    old = ce.FileList({"b": _sha("x"), "gone": _sha("y")}, frozenset({"d", "gone too"}), COMMIT)
    new = ce.load_list(ce.update_list(ce.write_list(old), ["d", "c", "b"]))
    assert new == ({"b": _sha("x")}, {"c", "d"}, COMMIT)


def test_a_name_that_would_add_a_line_to_the_list_is_refused() -> None:
    with pytest.raises(ce.ExportError, match="end of a line"):
        ce.update_list(ce.write_list(_listed()), [f"a\n{ce.NEW_MARKER}"])


@pytest.mark.parametrize("text", ["", f"{ce.NEW_MARKER}\n{ce.NEW_MARKER}\n"])
def test_a_list_without_its_marker_is_refused(text: str) -> None:
    with pytest.raises(ce.ExportError, match="exactly once"):
        ce.load_list(text)


@pytest.mark.parametrize(
    "line",
    ["hidden", "0a" * 31 + "  hidden", "0A" * 32 + "  hidden", "0a" * 32 + " hidden", "0a" * 32],
)
def test_a_path_without_its_content_is_not_approved(line: str) -> None:
    """So moving the marker below a path, the former way to approve it, does not work any more."""
    with pytest.raises(ce.ExportError, match="line 2 has no approval") as info:
        ce.load_list(f"# head\n{line}\n{ce.NEW_MARKER}\n")
    assert "hidden" not in str(info.value)


def test_a_path_is_approved_once() -> None:
    lines = f"{_sha('x')}  hidden\n{_sha('y')}  hidden\n{ce.NEW_MARKER}\n"
    with pytest.raises(ce.ExportError, match="line 2 names a path a second time"):
        ce.load_list(lines)


# --- the settings -------------------------------------------------------------


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("identity", "identity identity", "not valid TOML"),
        ("identity", "other", "identity is missing"),
        ("program", "programs", "patterns.program is missing"),
        (r"['\bhidden-project\b']", "[]", "patterns.repository is missing"),
        (r"\bhidden-project\b", "hidden-project(", "pattern 1 of patterns.repository"),
        (r"\bhidden-project\b", "(hidden-project)?", "pattern 1 of patterns.repository"),
        (r"\bhidden-project\b", "hidden{99999999999}", "pattern 1 of patterns.repository"),
        ("[patterns]", "[patterns]\nhots = ['x']", "1 unknown kind"),
    ],
)
def test_wrong_settings_stop_the_check_without_showing_a_word(
    old: str,
    new: str,
    message: str,
) -> None:
    with pytest.raises(ce.ExportError, match=message) as info:
        ce.load_settings(SETTINGS.replace(old, new, 1))
    assert "hidden" not in str(info.value)


GOOD = '{ count = 1, sha256 = "' + "0a" * 32 + '" }'


@pytest.mark.parametrize(
    "entry",
    [
        f'kind = "log"\nfiles = {{ hidden = {GOOD} }}',
        f'kind = "log"\nfiles = {{ hidden = {GOOD} }}\nreason = " "',
        f'files = {{ hidden = {GOOD} }}\nreason = "r"',
        f'kind = "hidden"\nfiles = {{ hidden = {GOOD} }}\nreason = "r"',
        'kind = "log"\nreason = "r"',
        'kind = "log"\nreason = "r"\nfiles = {}',
        'kind = "log"\nreason = "r"\nfiles = ["hidden"]',
        *(
            f'kind = "log"\nreason = "r"\nfiles = {{ hidden = {value} }}'
            for value in (
                "1",
                "{ count = 1 }",
                GOOD.replace("count = 1", "count = 0"),
                GOOD.replace("count = 1", "count = true"),
                GOOD.replace("0a", "0A"),
                GOOD.replace("0a0a", "0a", 1),
                GOOD.replace("count", "more = 1, count"),
            )
        ),
        'kind = "log"\nreason = "r"\npaths = [["hidden"], 7]',
    ],
)
def test_a_wrong_allowance_is_refused_without_showing_it(entry: str) -> None:
    with pytest.raises(ce.ExportError, match="allowance 1 needs") as info:
        ce.load_settings(f"{SETTINGS}\n[[allow]]\n{entry}\n")
    assert "hidden" not in str(info.value)


def test_a_file_has_one_allowance_of_a_kind() -> None:
    entry = '\n[[allow]]\nkind = "log"\nreason = "r"\nfiles = { a = ' + GOOD + " }\n"
    with pytest.raises(ce.ExportError, match="allowance 2 names a file a second time"):
        ce.load_settings(SETTINGS + entry * 2)


@pytest.mark.parametrize("name", ["patterns", "allow", "wheel_prefix"])
@pytest.mark.parametrize("value", ["3", '["hidden"]'])
def test_settings_of_a_wrong_type_end_in_one_sentence(
    tmp_path: Path,
    name: str,
    value: str,
) -> None:
    lines = [line for line in SETTINGS.splitlines() if not line.startswith((name, "[" + name))]
    _private_files(tmp_path)
    (tmp_path / ce.SETTINGS_FILE).write_text("\n".join([f"{name} = {value}", *lines]))
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "a").write_text("x")
    result = _run(tmp_path, "files", "x")
    assert (result.returncode, len(result.stderr.splitlines())) == (2, 1)
    assert "hidden" not in result.stderr


# --- wheel and sdist ----------------------------------------------------------


def _wheel(path: Path, files: dict[str, str]) -> Path:
    with zipfile.ZipFile(path, "w") as packed:
        for name, text in {**files, "pkg-1.dist-info/WHEEL": ""}.items():
            packed.writestr(name, text)
    return path


def _sdist(path: Path, files: dict[str, str]) -> Path:
    with tarfile.open(path, "w:gz") as tar:
        for name, text in {**files, "PKG-INFO": ""}.items():
            info = tarfile.TarInfo(f"pkg-1/{name}")
            info.size = len(text)
            tar.addfile(info, io.BytesIO(text.encode()))
    return path


def _run(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_export.py"), *args],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )


def _private_files(root: Path, *new: str, extra: str = "") -> None:
    (root / ce.SETTINGS_FILE).write_text(SETTINGS + extra)
    (root / ce.LIST_FILE).write_text(ce.write_list(_listed(*new)))


ALLOW_A = _entry("program", dict.fromkeys(("python/pkg/a.py", "b.md"), (1, "SpectroPro")))


@pytest.mark.parametrize("unpacked", [False, True])
def test_wheel_and_sdist_are_checked_as_files_of_the_repository(
    tmp_path: Path,
    unpacked: bool,
) -> None:
    """The allowance names the file in the repository; the one for a file not packed is no fault."""
    _private_files(tmp_path, extra=ALLOW_A)
    clean = {"a.py": "# SpectroPro\n"}
    wheel = _wheel(tmp_path / "p.whl", {f"pkg/{k}": v for k, v in clean.items()})
    sdist = _sdist(tmp_path / "p.tar.gz", {f"python/pkg/{k}": v for k, v in clean.items()})
    targets = [wheel, sdist]
    if unpacked:
        targets = [tmp_path / "w", tmp_path / "s"]
        with zipfile.ZipFile(wheel) as packed:
            packed.extractall(targets[0])
        with tarfile.open(sdist) as tar:
            tar.extractall(targets[1], filter="data")
    result = _run(tmp_path, "files", *map(str, targets))
    assert (result.returncode, result.stderr) == (0, "")


def test_a_finding_in_a_wheel_and_an_sdist_is_refused(tmp_path: Path) -> None:
    _private_files(tmp_path)
    wheel = _wheel(tmp_path / "p.whl", {"pkg/b.py": f"\n{HOME}", "pkg/run.log": ""})
    sdist = _sdist(tmp_path / "p.tar.gz", {"Cargo.toml": "bigbox"})
    result = _run(tmp_path, "files", str(wheel), str(sdist))
    assert result.returncode == 1
    assert result.stdout.splitlines() == [
        "  home-path: python/pkg/b.py:2",
        "  log: python/pkg/run.log",
        "  host: Cargo.toml:1",
        "check_export: 3 finding(s): home-path 1, host 1, log 1",
    ]


@pytest.mark.parametrize("name", [ce.SETTINGS_FILE, ce.LIST_FILE])
def test_the_command_stops_without_the_private_files(tmp_path: Path, name: str) -> None:
    _private_files(tmp_path)
    (tmp_path / name).unlink()
    (tmp_path / "x").mkdir()
    result = _run(tmp_path, "files", str(tmp_path / "x"))
    assert result.returncode == 2
    assert f"NOT CHECKED: {name} is missing" in result.stderr


@pytest.mark.parametrize("target", ["empty", "no-archive", "nowhere"])
def test_the_command_stops_when_there_is_nothing_to_check(tmp_path: Path, target: str) -> None:
    _private_files(tmp_path)
    (tmp_path / "empty").mkdir()
    (tmp_path / "no-archive").write_text("x")
    assert _run(tmp_path, "files", target).returncode == 2


def test_an_allowance_for_the_metadata_of_a_wheel_has_no_version(tmp_path: Path) -> None:
    """It counts for every version, and a check of the repository does not miss it."""
    allowing = _allowing("program", {"dist-info/sbom.json": (1, "SpectroPro")})
    wheel = _wheel(tmp_path / "p.whl", {"pkg-1.dist-info/sbom.json": "SpectroPro"})
    assert _check(ce.read_archive(wheel), allowing) == []
    assert _check({"a.py": b""}, allowing) == []
    clean = _wheel(tmp_path / "q.whl", {"pkg-2.dist-info/sbom.json": "x"})
    assert _check(ce.read_archive(clean), allowing) == [
        ("allowance", "dist-info/sbom.json", 0),
    ]


@pytest.mark.parametrize("name", ["p.whl", "p.tar.gz"])
def test_an_archive_that_is_cut_off_ends_in_one_sentence(tmp_path: Path, name: str) -> None:
    _private_files(tmp_path)
    make = _wheel if name == "p.whl" else _sdist
    path = make(tmp_path / name, {"a.py": "".join(chr(33 + i * i % 90) for i in range(9000))})
    whole = path.read_bytes()
    for size in (len(whole) // 3, len(whole) - 30, len(whole) - 9):
        path.write_bytes(whole[:size])
        result = _run(tmp_path, "files", str(path))
        assert (result.returncode, len(result.stderr.splitlines())) == (2, 1), size


@pytest.mark.filterwarnings("ignore:Duplicate name")
def test_two_files_of_one_name_in_an_archive_are_refused(tmp_path: Path) -> None:
    with zipfile.ZipFile(tmp_path / "p.whl", "w") as packed:
        packed.writestr("a.py", "bigbox")
        packed.writestr("a.py", "harmless")
    with pytest.raises(ce.ExportError, match="two files of the same name"):
        ce.read_archive(tmp_path / "p.whl")


# --- a commit -----------------------------------------------------------------


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    name, mail = IDENTITY.removesuffix(">").split(" <")
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.name", name)
    _git(tmp_path, "config", "user.email", mail)
    return tmp_path


def _commit_places(
    repo: Path,
    commit: str,
    settings: ce.Settings,
    listed: ce.FileList | None = None,
) -> list[tuple[str, str, int]]:
    return [finding[:3] for finding in ce.check_commit(repo, commit, settings, listed)]


def _commit(repo: Path, message: str, *options: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message, *options)
    return _git(repo, "rev-parse", "HEAD")


def test_a_clean_commit_passes(repo: Path, settings: ce.Settings) -> None:
    (repo / "a").write_text("x\n")
    listed = _listed(a="x\n")
    assert ce.check_commit(repo, _commit(repo, "all well"), settings, listed) == []


def test_the_private_files_themselves_are_refused(settings: ce.Settings) -> None:
    files = {ce.SETTINGS_FILE: b"", f"x/{ce.LIST_FILE}": b""}
    assert _check(files, settings) == [
        ("private-file", ce.SETTINGS_FILE, 0),
        ("private-file", f"x/{ce.LIST_FILE}", 0),
    ]


def test_message_author_committer_and_links_of_a_commit_are_checked(
    repo: Path,
    settings: ce.Settings,
) -> None:
    (repo / "link").symlink_to(HOME)
    commit = _commit(repo, "one\n\nsee TICKET-7", "--author=Ada <ada@example.org>")
    assert _commit_places(repo, commit, settings) == [
        ("home-path", "link", 1),
        ("identity", "(commit)", 2),
        ("reference", "(commit message)", 3),
    ]


def test_the_committer_counts_too(
    repo: Path,
    settings: ce.Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (repo / "a").write_text("x\n")
    _git(repo, "add", "-A")
    author = IDENTITY
    monkeypatch.setenv("GIT_COMMITTER_EMAIL", "ada@example.org")
    commit = _commit(repo, "x", f"--author={author}")
    assert _commit_places(repo, commit, settings) == [("identity", "(commit)", 3)]


@pytest.mark.parametrize(
    "path",
    ["PKG-INFO", "pkg-1.dist-info/WHEEL", "docs/pkg-1.dist-info/WHEEL"],
)
def test_a_commit_with_the_marks_of_a_package_still_needs_the_list(
    repo: Path,
    settings: ce.Settings,
    path: str,
) -> None:
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text("")
    (repo / "a").write_text("x\n")
    listed = _listed(**{path: ""})
    assert _commit_places(repo, _commit(repo, "x"), settings, listed) == [("unlisted", "a", 0)]


def test_only_a_wheel_at_the_top_of_a_folder_makes_it_a_package(settings: ce.Settings) -> None:
    files = {"docs/pkg-1.dist-info/WHEEL": b"", "a": b""}
    assert ce.as_in_repository(files, "python/") == (files, False)


def test_a_replaced_object_is_not_looked_at(repo: Path, settings: ce.Settings) -> None:
    """A push sends the real file, whatever ``git replace`` shows here."""
    (repo / "a").write_text("bigbox\n")
    commit = _commit(repo, "x")
    (repo / "b").write_text("clean\n")
    clean = _git(repo, "hash-object", "-w", "b")
    _git(repo, "replace", _git(repo, "rev-parse", f"{commit}:a"), clean)
    assert _git(repo, "show", f"{commit}:a") == "clean"
    assert _commit_places(repo, commit, settings) == [("host", "a", 1)]


def test_an_attribute_cannot_hide_a_file(repo: Path, settings: ce.Settings) -> None:
    (repo / ".gitattributes").write_text("a export-ignore\n")
    (repo / "a").write_text("bigbox\n")
    commit = _commit(repo, "x")
    assert _commit_places(repo, commit, settings) == [("host", "a", 1)]


def test_a_submodule_stops_the_check(repo: Path, settings: ce.Settings) -> None:
    (repo / "a").write_text("x\n")
    inner = _commit(repo, "x")
    _git(repo, "update-index", "--add", "--cacheinfo", f"160000,{inner},vendored")
    _git(repo, "commit", "-q", "-m", "y")
    with pytest.raises(ce.ExportError, match="submodule"):
        ce.check_commit(repo, "HEAD", settings, None)


def test_a_missing_object_ends_in_one_sentence(repo: Path) -> None:
    (repo / "a").write_text("x\n")
    commit = _commit(repo, "x")
    blob = _git(repo, "rev-parse", f"{commit}:a")
    (repo / ".git" / "objects" / blob[:2] / blob[2:]).unlink()
    with pytest.raises(ce.ExportError, match="1 file"):
        ce.read_tree(repo, commit)


@pytest.mark.parametrize("error", [ValueError, KeyError, RecursionError, OverflowError])
def test_an_error_nobody_expected_is_named_without_its_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: type[Exception],
) -> None:
    """The text of an error can quote the value that caused it."""
    _private_files(tmp_path)
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "a").write_text("x")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ce, "check", mock.Mock(side_effect=error("hidden")))
    assert ce.main(["files", "x"]) == 2
    out, err = capsys.readouterr()
    assert (out, err) == ("", f"check_export: NOT CHECKED: unexpected {error.__name__}\n")


def test_the_private_files_come_from_the_named_commit(repo: Path) -> None:
    _private_files(repo, "a")
    first = _commit(repo, "x")
    (repo / ce.SETTINGS_FILE).unlink()
    assert ce.read_private(repo, first)[1].new == {"a"}
    with pytest.raises(ce.ExportError, match="is missing"):
        ce.read_private(repo)


# --- this repository ----------------------------------------------------------


class Own(NamedTuple):
    """The state of this repository.

    Attributes:
        paths: The published files.
        listed: The list of files.
        findings: What the check finds in the published files.
    """

    paths: set[str]
    listed: ce.FileList
    findings: list[ce.Finding]


@pytest.fixture(scope="module")
def own() -> Own:
    if not (ROOT / ce.SETTINGS_FILE).is_file():
        pytest.skip("the private files are not published")
    files = {
        path: (ROOT / path).read_bytes()
        for path in git_paths("ls-files", "-z", cwd=ROOT)
        if is_published(path) and (ROOT / path).is_file()
    }
    return _own(files)


def _own(files: dict[str, bytes]) -> Own:
    """Check the published files; an error shows no frame, since its arguments are private words."""
    problem = ""
    try:
        settings, listed = ce.read_private(ROOT)
        return Own(set(files), listed, ce.check(files, settings))
    except ce.ExportError as error:
        problem = str(error)
    except ce.UNEXPECTED_ERRORS as error:
        problem = type(error).__name__
    pytest.fail(problem, pytrace=False)


def test_a_failure_with_the_real_settings_shows_no_private_word(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    word = "made" + "upword"
    text = SETTINGS.replace(r"['\bSpectroPro\b']", f"['{word}', '(']", 1)
    (tmp_path / ce.SETTINGS_FILE).write_text(text)
    (tmp_path / ce.LIST_FILE).write_text(f"{ce.NEW_MARKER}\n")
    monkeypatch.setattr(sys.modules[__name__], "ROOT", tmp_path)
    with pytest.raises(pytest.fail.Exception) as caught:
        _own({})
    assert not caught.value.pytrace
    assert "pattern 2 of patterns.program" in str(caught.value)
    assert word not in str(caught.value)


def test_the_list_names_every_published_file(own: Own) -> None:
    listed = own.listed.approved.keys() | own.listed.new
    update = "run: python3 scripts/publish_exclusions.py --update-list"
    assert (own.paths - listed, listed - own.paths) == (set(), set()), update


def test_every_allowance_of_this_repository_holds(own: Own) -> None:
    entries = "see them with: python3 scripts/publish_approval.py exceptions"
    assert [f for f in own.findings if f.kind == "allowance"] == [], entries


def test_no_log_no_credential_and_no_session_is_published(own: Own) -> None:
    never = {"log", "credential", "assigned-secret", "session-link", "archive", "repository"}
    assert [f for f in own.findings if f.kind in never] == []


def test_the_command_updates_the_list(repo: Path) -> None:
    _private_files(repo, "README.md", "docs/gone.md")
    (repo / "README.md").write_text("x\n")
    (repo / "docs").mkdir()
    (repo / "docs" / "new.md").write_text("x\n")
    _commit(repo, "x")
    script = ROOT / "scripts" / "publish_exclusions.py"
    subprocess.run([sys.executable, str(script), "--update-list"], cwd=repo, check=True)
    text = (repo / ce.LIST_FILE).read_text()
    assert ce.load_list(text) == ({}, {"README.md", "docs/new.md"}, None)


def test_the_private_files_are_never_published() -> None:
    assert not is_published(ce.SETTINGS_FILE)
    assert not is_published(ce.LIST_FILE)
