#!/usr/bin/env python3
r"""Look for private content in an export before it leaves the machine.

An export is what a reader outside receives: a commit, a folder, a wheel or an sdist, packed or
unpacked. :func:`check` returns a :class:`Finding` for each place with something that must not go
out. A finding has a kind, a file and a line. It never has the text that was found: the output of
this module is itself a log, and a secret in it would be a second leak. For the same reason a file
name is shown with ``***`` in place of a private part.

The kinds:

* ``credential``: tokens, private keys, passwords in a URL, and files made to hold them;
  ``assigned-secret``: a literal assigned to a name such as ``password``, which can be made up;
* ``host``: private network addresses, and the host names of the settings;
* ``reference``, ``repository``, ``program``: numbers of private trackers, names of private
  repositories and names of programs, all from the settings;
* ``home-path``: a path in the home directory of a person. ``runner``, the account of hosted CI
  machines, is no person;
* ``session-link``: a link to a conversation with an assistant;
* ``log``: a log or session record, by its name or by its content;
* ``metadata``: author or date in a picture, a PDF or a notebook;
* ``archive``: a packed file inside the export, which is not looked into;
* ``identity``: the author or committer of a commit is not the one of the settings;
* ``unlisted``, ``unapproved``: the file is not on the list, or the owner has not approved it yet;
* ``private-file``: the export holds one of the two files of this check;
* ``allowance``: a file has another number of findings of a kind than the settings allow, or the same
  number with another content. The allowance does not count then, so its findings are reported too.

The module holds no private word and reads two files that are never published. Without them it
raises :class:`ExportError`, because a check without its words would pass. :data:`SETTINGS_FILE` is
TOML::

    identity = "name <address>"      # author and committer of a published commit
    wheel_prefix = "python/"         # where the packages of a wheel lie in the repository

    [patterns]                       # regular expressions; each kind needs at least one
    host = ['(?i)\bgit\.example\b']
    reference = ['\bTICKET-\d+']
    repository = ['\bsecret-project\b']
    program = ['\bSomeProgram\b']

    [[allow]]                        # one kind, with the reason and what is allowed in each file
    kind = "program"
    reason = "title of a publication"
    [allow.files]
    "docs/history.md" = { count = 2, sha256 = "<64 hexadecimal digits>" }

The SHA-256 of an allowance is that of the matches, sorted and with a zero byte between them, for the
kinds of :data:`WORD_KINDS`: their patterns cover the whole private word, and a file such as
``pyproject.toml`` may change around it. For every other kind it is that of the file, because the
pattern ends before the private part does: it finds the start of a home path or the first line of a
key, and other content could follow. ``scripts/publish_approval.py exceptions`` prints the entries.

:data:`LIST_FILE` has one path per line. Those above the line :data:`NEW_MARKER` are approved, each
with the SHA-256 of the content that the owner has looked at; those below it are new. The owner
approves with ``scripts/publish_approval.py``. An approval is for the file: a later content passes
when this check finds nothing in it, and the SHA-256 only tells the review what changed since.

The check is a search by pattern, and no pattern finds every log or every secret. The owner looks at
a file when it becomes public and when something is found in it. In a file that is public already,
nobody has to look at what the check does not recognise:

* names of persons, unpublished results in prose, text in pictures, and encoded content such as
  Base64;
* a secret that has no form of its own and whose name says nothing, or that holds a ``$``, or that is
  shorter than 6 characters. Outside configuration files, shell scripts and files without an
  extension it is found only in quotes and from 12 characters on;
* a log under a harmless name with fewer than :data:`LOG_LINES` lines of a known form, or whose
  lines have only a number for the time, or that is the output of a tool whose form is not in this
  module, such as git, npm, docker or a type checker. On a page (Markdown, HTML, a notebook) output of
  a tool counts from :data:`PAGE_LINES` lines on, since a short sample is documentation;
* author and date in files other than PNG, JPEG, PDF, SVG and notebooks; of a JPEG only whether it
  has a block for them.

No message holds a private word: neither a finding, nor an error of the settings, nor an unexpected
error, of which only the name of its class is shown. A file name is shown with ``***``.

Standard library only, so that a job without an environment and other repositories can use it.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import lzma
import os
import re
import subprocess
import sys
import tarfile
import tomllib
import zipfile
import zlib
from bisect import bisect_left
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any, NamedTuple

SETTINGS_FILE = "PUBLISH_CHECK.toml"
"""The private words and the allowances, at the root of the repository."""

LIST_FILE = "PUBLISH_FILES.txt"
"""The list of the files that may be published, at the root of the repository."""

NEW_MARKER = "# NEW, NOT APPROVED:"
"""The line of the list that separates approved paths from new ones."""

LIST_HEAD = f"""\
# Files that may be published. PRIVATE: this list is never published itself.
# Above the line "{NEW_MARKER.removeprefix("# ")}" are the files the owner has approved, each with the
# SHA-256 of the content that was looked at. A file that is not there stops the publish. Another content
# passes if scripts/check_export.py finds nothing in it.
# See what waits:  python3 scripts/publish_approval.py review
# Approve it:      python3 scripts/publish_approval.py approve COMMIT
#                  Only the owner runs this, by hand, after looking.
# New files:       python3 scripts/publish_exclusions.py --update-list   (approves nothing)
# The check for logs and secrets knows forms, not meaning, and does not find every one.
"""
"""The first lines of the list, for its reader."""

COMMIT_LINE = "# Approved commit: "
"""Begins the line of the list with the commit from which the approved content was taken."""

SETTINGS_KINDS = ("host", "reference", "repository", "program")
"""The kinds whose patterns the settings have to give."""

LOG_LINES = 3
"""So many lines of a log make a file a log."""

PAGE_LINES = 20
"""So many lines of output of a known tool make a page a log."""

MAX_INFLATED = 64 * 1024 * 1024
"""The largest part of a compressed stream that is read, in bytes."""

_NO_PLACEHOLDER = (
    r"(?!(?:your[-_]|x{3,}|\*{3,}|\.{3}|(?:change[-_]?me|example|placeholder|dummy|redacted"
    r"|none|null|true|false|todo|inherit)\b))"
)
_SECRET_KEY = r"(?:password|passwd|passphrase|_pass|secret(?:[_-]?key)?|token|credentials?|(?:api|private|access)[_-]?key)"

_PATTERNS: dict[str, tuple[str, ...]] = {
    "credential": (
        r"-----BEGIN [A-Z ]*PRIVATE KEY(?: BLOCK)?-----",
        r"\bgh[pousr]_[A-Za-z0-9]{20,}",
        r"\bgithub_pat_\w{20,}",
        r"\bgl[a-z]{1,5}-[\w-]{20,}",
        r"\b(?:AKIA|ASIA)[0-9A-Z]{16}",
        r"\bAIza[\w-]{30,}",
        r"\bxox[abeprs]-[\w-]{10,}",
        r"\bsk-[\w-]{20,}",
        r"\b[rs]k_(?:live|test)_[A-Za-z0-9]{16,}",
        r"\bhooks\.slack\.com/services/\w+/\w+/\w+",
        rf"(?i)\bmachine\s+\S+\s+login\s+\S+\s+password\s+{_NO_PLACEHOLDER}[^\s$%{{<]\S{{5,}}",
        r"\"auth\"\s*:\s*\"[A-Za-z0-9+/]{16,}={0,2}\"",
        r"\bpypi-[\w-]{30,}",
        r"\b(?:npm|hf)_[A-Za-z0-9]{30,}",
        r"\beyJ[\w-]{10,}\.eyJ[\w-]{10,}",
        r"(?i)\bauthorization[\"']?\s*[:=]\s*[\"']?(?:basic|bearer)\s+[\w+/=.-]{12,}",
        rf"(?i)\b(?:private|job|deploy)-token[\"']?\s*[:=]\s*[\"']?{_NO_PLACEHOLDER}[\w.-]{{8,}}",
        rf"(?i)_(?:authToken|auth|password)\s*=\s*[\"']?{_NO_PLACEHOLDER}[\w+/=.-]{{8,}}",
        r"\b[a-z][a-z0-9+]{0,20}://[^\s/:@'\"<>{}$]+:[^\s/@'\"<>{}$]+@",
        r"\b[a-z][a-z0-9+]{0,20}://[\w.~-]{16,}@",
    ),
    "assigned-secret": (
        rf"(?i){_SECRET_KEY}[\"']?\s*[:=]\s*[\"']{_NO_PLACEHOLDER}[^\"'\s${{}}<>]{{12,}}[\"']",
        rf"(?i)<{_SECRET_KEY}>{_NO_PLACEHOLDER}[^<>\s${{}}]{{6,}}</",
        rf"(?i)--(?:[a-z]+-)*{_SECRET_KEY}[= ][\"']?{_NO_PLACEHOLDER}[^\s\"'$<>{{}}\[-][^\s\"'$<>{{}}]{{11,}}",
    ),
    "host": (
        r"(?<![\d.])(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))(?:\.\d{1,3}){2}(?![\d.])",
    ),
    "home-path": (
        r"/(?:home|Users)/(?!runner/)[A-Za-z]",
        r"\b[A-Za-z]:\\{1,2}Users\\{1,2}(?!runner)\w",
        r"~/\.local/state/",
    ),
    "session-link": (
        r"\bclaude\.ai/(?:code|chat|share|public)/",
        r"\bchatgpt\.com/(?:c|g|share|codex)/",
        r"\bsession_0[A-Za-z0-9]{15,}",
    ),
    "log": (
        r"[\"'](?:sessionId|parentUuid|tool_use_id|hook_event_name)\\?[\"']\s*:",
        r"[\"']type\\?[\"']\s*:\s*\\?[\"']tool_(?:use|result)\\?[\"']",
        r"(?m)^commit [0-9a-f]{40}\b.*\n(?:Merge: .*\n)?Author: ",
        r"(?m)^Script (?:started|done) on \d{4}-",
        r"\bRunning with gitlab-runner \d|\bsection_start:\d+:",
        r"(?m)^##\[(?:group|endgroup|command|debug|error|warning)\]",
        r"(?m)^[^\w\n]{0,2}(?:\([\w.-]+\) ?)?\[?[a-z_][\w.-]*@[\w.-]+[: ][^\s\]]*\]? ?[$#%] ",
    ),
}
"""What is private in every repository. The settings add to it."""

WORD_KINDS = frozenset({"reference", "repository", "program"})
"""The kinds whose match is the whole private word. An allowance for them is bound to the matches."""

ALLOWED_KINDS = frozenset({*_PATTERNS, *SETTINGS_KINDS, "metadata", "archive"})
"""The kinds that an allowance may name."""

DIST_INFO = "dist-info/"
"""The folder ``<name>-<version>.dist-info`` of a wheel in findings and allowances."""

_CONFIG_NAME = re.compile(
    r"(?i)\.(?:ya?ml|sh|bash|zsh|toml|env|ini|cfg|conf|properties|service)$"
    r"|(?:^|/)\.?[^/.]+$|(?:^|/)\.env\.[^/]+$",
)
_CONFIG_SECRET = re.compile(
    rf"(?i){_SECRET_KEY}[\"']?(?:[ \t]*:[ \t]+|[ \t]*=[ \t]*)[\"']?{_NO_PLACEHOLDER}"
    r"[^\s\"'$<>{}\[(*&!|#`][^\s\"'$<>]{5,}[\"']?(?=\s|$)",
)
_CREDENTIAL_NAME = re.compile(
    r"(?i)(?:^|/)(?:\.env(?:\.(?!example$)[^/]+)?|\.npmrc|\.netrc|_netrc|\.pypirc|\.git-credentials"
    r"|credentials\.json|id_(?:rsa|dsa|ecdsa|ed25519))$"
    r"|\.(?:pem|key|p12|pfx|jks|ppk|kdbx)$",
)
_LOG_NAME = re.compile(
    r"(?i)(?:^|/)(?:logs?|\.pytest_logs|test-results|vibe-sessions)/"
    r"|(?:^|/)transcript|(?:^|/)violations-blocked\.txt$|(?:^|[/_.-])logs?\.txt$"
    r"|\.(?:log|jsonl|ndjson|out|err|stdout|stderr|bak|pid)(?:[.-][\w.-]+)?$"
    r"|(?:^|/)\.(?:\w+_history|lesshst|viminfo)$"
    r"|\.local\.[^/]+$",
)
_DIST_INFO = re.compile(r"[^/]+\.dist-info/")
_WHEEL = re.compile(r"[^/]+\.dist-info/WHEEL")
_ANSI = re.compile(r"\x1b\[[\d;]*[A-Za-z]")
_DATE = r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d"
_LOG_LINE = re.compile(
    r"(?m)^(?:"
    # A time stamp first, after a process number, a level or the first key of an object.
    r"[ \t]*[^\w\n]{0,3}(?:\[?\d{1,7}\]?[ :]+)?(?:(?:DEBUG|INFO|WARN(?:ING)?|ERROR)[^\w\n]{1,4})?"
    rf"(?:\"\w+\": *\")?(?:{_DATE}|\d\d:\d\d:\d\d\b|[A-Z][a-z]{{2}} [ \d]\d \d\d:\d\d:\d\d )"
    # A time stamp anywhere in an object on one line.
    rf"|[ \t]*\{{[ \t]*\"[^\n]*\"{_DATE}"
    # A request in the log of a web server.
    r"|\S+ \S+ \S+ \[\d\d/[A-Z][a-z]{2}/\d{4}:\d\d:\d\d:\d\d)",
)
_TOOL_LINE = re.compile(
    r"(?m)^(?:=+ test session starts =+|platform \w+ -- Python|rootdir: |collected \d+ items?"
    r"|[\w/.-]+\.py [.sFxEX]+ +\[ *\d+%\]|=+ .*\b(?:passed|failed)\b.* in [\d.:]+"
    r"|(?:PASSED|FAILED|ERROR) \S+::"
    r"| +(?:Compiling|Downloaded|Checking|Finished|Running|Doc-tests) \S+ "
    # A traceback, a stack, the messages of a compiler or a linter, and lines of Python's logging.
    r"|[^\w\n]{0,8}(?:Exception Group )?Traceback \(most recent call last\):"
    r"|[^\w\n]{0,40}File \"[^\"\n]+\", line \d+| +at [^\n]{0,300}:\d+:\d+\)?$"
    r"|[^\s:]+:\d+:\d+: (?:(?:fatal )?error|warning|note)\b| *--> [^\s:]+:\d+:\d+"
    r"|(?:DEBUG|INFO|WARNING|ERROR|CRITICAL):[\w.]+:"
    # A prompt of a shell, and the speakers of a conversation.
    r"|(?:[❯➜]|PS [A-Z]:\\[^>\n]*>|(?:ba|z)?sh-\d[\d.]*[$#%]) "
    r"|[>#* ]*(?:Human|User|Assistant):"
    r"|running \d+ tests?$|test \S+ \.\.\. (?:ok|FAILED|ignored)|test result: )",
)
_PAGE_NAME = re.compile(r"(?i)\.(?:md|rst|html?|ipynb)$")
_PACKED = (b"PK\x03\x04", b"\x1f\x8b", b"BZh", b"\xfd7zXZ", b"\x28\xb5\x2f\xfd", b"7z\xbc\xaf")
_UNREADABLE = (
    OSError,
    EOFError,
    RuntimeError,
    ValueError,
    tarfile.TarError,
    zipfile.BadZipFile,
    zlib.error,
    lzma.LZMAError,
)
"""What the standard library raises for a file that is cut off, locked, damaged or no archive."""
_PNG = b"\x89PNG\r\n\x1a\n"
_PNG_PRIVATE = re.compile(rb"(?i)tIME|eXIf|[tzi]..t(?:author|artist|copyright|creation|date:)")
_ZLIB_START = re.compile(rb"\x78[\x01\x5e\x9c\xda]")
_PDF_STREAM = re.compile(rb"(?<!end)stream\r?\n")
_JPEG = b"\xff\xd8\xff"
_XMP = r"<dc:(?:creator|date)\b|\b(?:xmp|photoshop|exif):\w*Date\w*\s*[=>]"
_MARKS = (
    # Those of UTF-32 come first: the little one starts like that of UTF-16.
    (b"\xff\xfe\0\0", "utf-32"),
    (b"\0\0\xfe\xff", "utf-32"),
    (b"\xff\xfe", "utf-16"),
    (b"\xfe\xff", "utf-16"),
)
_WIDE = {
    (False, True, True, True): "utf-32-le",
    (True, True, True, False): "utf-32-be",
    (False, True, False, True): "utf-16-le",
    (True, False, True, False): "utf-16-be",
}
"""The encodings by the bytes of four that are 0 in text without a mark."""
_METADATA = {
    "pdf": re.compile(rf"/(?:Author|CreationDate|ModDate)\s*[(<]|{_XMP}"),
    "xmp": re.compile(_XMP),
    "notebook": re.compile(
        r"\"(?:authors?|iopub\.[\w.]+|shell\.execute_reply|ExecuteTime)\"\s*:",
    ),
}


UNEXPECTED_ERRORS = (ArithmeticError, LookupError, RuntimeError, TypeError, ValueError)
"""Errors whose text can quote the value that caused them. Only the class is shown."""

_DIGEST = re.compile(r"[0-9a-f]{64}")
_APPROVED_LINE = re.compile(r"([0-9a-f]{64})  (.+)")


class ExportError(Exception):
    """The check cannot be made, so nothing may go out. The message holds no private word."""


class Finding(NamedTuple):
    """A place with something that must not go out.

    Attributes:
        kind (str): What it is, see the module docstring.
        path (str): The file, with ``***`` for a private part of its name.
        line (int): The line; 0 for the name or the whole file.
        note (str): What is wrong with an allowance or an approval, else empty.
    """

    kind: str
    path: str
    line: int
    note: str = ""


class Allowance(NamedTuple):
    """What is allowed, or found, of one kind in one file.

    Attributes:
        count (int): The number of matches; of a log its lines.
        sha256 (str): That of the matches or of the file, see the module docstring.
    """

    count: int
    sha256: str


class Settings(NamedTuple):
    """The content of :data:`SETTINGS_FILE`.

    Attributes:
        patterns (dict[str, list[re.Pattern[str]]]): The expressions of each kind, those of this
            module included.
        allowed (dict[tuple[str, str], Allowance]): What is allowed by kind and path.
        identity (str): ``name <address>`` of a published commit.
        wheel_prefix (str): Where the packages of a wheel lie in the repository.
    """

    patterns: dict[str, list[re.Pattern[str]]]
    allowed: dict[tuple[str, str], Allowance]
    identity: str
    wheel_prefix: str


class FileList(NamedTuple):
    """The content of :data:`LIST_FILE`.

    Attributes:
        approved (dict[str, str]): The SHA-256 of the content that was looked at, by path.
        new (frozenset[str]): The paths that wait for approval.
        commit (str | None): The commit from which the approved content was taken.
    """

    approved: dict[str, str]
    new: frozenset[str]
    commit: str | None


def digest(data: bytes) -> str:
    """Give the SHA-256 of a content as in the list and the settings."""
    return hashlib.sha256(data).hexdigest()


def load_settings(text: str) -> Settings:
    """Read the settings.

    Args:
        text (str): The content of :data:`SETTINGS_FILE`.

    Returns:
        Settings: The patterns with those of this module, and the allowances.

    Raises:
        ExportError: The text is no TOML, a kind has no pattern, a pattern is wrong, or an
            allowance has no reason. The message names the place and not the content.
    """
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        raise ExportError(f"{SETTINGS_FILE} is not valid TOML") from None
    patterns = {kind: [re.compile(p) for p in own] for kind, own in _PATTERNS.items()}
    given, entries = data.get("patterns", {}), data.get("allow", [])
    identity, prefix = data.get("identity"), data.get("wheel_prefix", "")
    if not isinstance(given, dict):
        raise ExportError(f"{SETTINGS_FILE}: patterns is no table")
    for kind in SETTINGS_KINDS:
        words = given.get(kind)
        if not words or not isinstance(words, list):
            raise ExportError(f"{SETTINGS_FILE}: patterns.{kind} is missing or empty")
        patterns.setdefault(kind, []).extend(_compiled(kind, words))
    if unknown := set(given) - set(SETTINGS_KINDS):
        raise ExportError(f"{SETTINGS_FILE}: {len(unknown)} unknown kind(s) under patterns")
    if not isinstance(identity, str) or not identity:
        raise ExportError(f"{SETTINGS_FILE}: identity is missing")
    if not isinstance(prefix, str):
        raise ExportError(f"{SETTINGS_FILE}: wheel_prefix is no text")
    if not isinstance(entries, list):
        raise ExportError(f"{SETTINGS_FILE}: allow is no list of tables")
    allowed: dict[tuple[str, str], Allowance] = {}
    for number, entry in enumerate(entries, start=1):
        for pair, allowance in _allowance(number, entry).items():
            if pair in allowed:
                raise ExportError(f"{SETTINGS_FILE}: allowance {number} names a file a second time")
            allowed[pair] = allowance
    return Settings(patterns, allowed, identity, prefix)


def _compiled(kind: str, words: list[Any]) -> Iterator[re.Pattern[str]]:
    """Compile the patterns of a kind; one that matches nothing at all is an error."""
    for number, word in enumerate(words, start=1):
        try:
            pattern = re.compile(word)
        except (re.error, *UNEXPECTED_ERRORS):
            pattern = None
        if pattern is None or pattern.search(""):
            raise ExportError(f"{SETTINGS_FILE}: pattern {number} of patterns.{kind} is not usable")
        yield pattern


def _allowance(number: int, entry: object) -> dict[tuple[str, str], Allowance]:
    """Give what an entry ``[[allow]]`` allows by kind and path."""
    match entry:
        case {"kind": str(kind), "reason": str(reason), "files": dict(files)} if (
            kind in ALLOWED_KINDS and reason.strip()
        ):
            allowed = {(kind, path): _allowed_in_file(value) for path, value in files.items()}
            if allowed and None not in allowed.values():
                return {pair: value for pair, value in allowed.items() if value is not None}
    raise ExportError(
        f"{SETTINGS_FILE}: allowance {number} needs a known kind, a reason and files, each with"
        " its count and sha256",
    )


def _allowed_in_file(value: object) -> Allowance | None:
    """Read ``{ count = ..., sha256 = ... }``; ``None`` if it is anything else."""
    match value:
        case {"count": int(count), "sha256": str(sha), **more} if (
            not more and type(count) is int and count > 0 and _DIGEST.fullmatch(sha)
        ):
            return Allowance(count, sha)
    return None


def load_list(text: str) -> FileList:
    """Read the list of files.

    Args:
        text (str): The content of :data:`LIST_FILE`.

    Returns:
        FileList: The approved and the new paths.

    Raises:
        ExportError: :data:`NEW_MARKER` is not there exactly once, or a line above it is no approval
            with a content, or names a path again. The message has the number of the line.
    """
    lines = text.split("\n")
    if lines.count(NEW_MARKER) != 1:
        raise ExportError(f"{LIST_FILE} needs the line {NEW_MARKER!r} exactly once")
    at = lines.index(NEW_MARKER)
    approved: dict[str, str] = {}
    commit = None
    for number, line in enumerate(lines[:at], start=1):
        if line.startswith(COMMIT_LINE):
            commit = line.removeprefix(COMMIT_LINE)
        if not line or line.startswith("#"):
            continue
        entry = _APPROVED_LINE.fullmatch(line)
        if entry is None:
            raise ExportError(f"{LIST_FILE}: line {number} has no approval of a content")
        if entry[2] in approved:
            raise ExportError(f"{LIST_FILE}: line {number} names a path a second time")
        approved[entry[2]] = entry[1]
    new = frozenset(line for line in lines[at + 1 :] if line and line not in approved)
    return FileList(approved, new, commit)


def write_list(listed: FileList) -> str:
    """Write the list of files, sorted, as :func:`load_list` reads it.

    Raises:
        ExportError: A path holds the end of a line. It could add an approval to the list.
    """
    if any("\n" in path for path in (*listed.approved, *listed.new)):
        raise ExportError("a file name holds the end of a line; it cannot be on the list")
    commit = [f"{COMMIT_LINE}{listed.commit}"] if listed.commit else []
    approved = [f"{sha}  {path}" for path, sha in sorted(listed.approved.items())]
    return LIST_HEAD + "\n".join([*commit, *approved, NEW_MARKER, *sorted(listed.new), ""])


def update_list(text: str, paths: Iterable[str]) -> str:
    """Bring the list up to date: unknown paths go below the marker, gone ones leave.

    Args:
        text (str): The content of :data:`LIST_FILE`.
        paths (Iterable[str]): The paths that would be published.

    Returns:
        str: The new content. No path gets approved by this, and an approval stays as it is, also
            for a file that has another content now.
    """
    old = load_list(text)
    now = frozenset(paths)
    approved = {path: sha for path, sha in old.approved.items() if path in now}
    return write_list(FileList(approved, now.difference(approved), old.commit))


def _git(root: Path, *args: str, stdin: bytes = b"") -> bytes:
    """Run git and return its output; a failure is an :class:`ExportError` without git's text.

    A push sends the real objects, so a local replacement (``git replace``) must not stand in here.
    """
    env = {**os.environ, "GIT_NO_REPLACE_OBJECTS": "1"}
    done = subprocess.run(
        ["git", *args],
        cwd=root,
        env=env,
        input=stdin,
        capture_output=True,
        check=False,
    )
    if done.returncode != 0:
        raise ExportError(f"git {args[0]} failed with exit code {done.returncode}")
    return done.stdout


def read_tree(root: Path, rev: str) -> dict[str, bytes]:
    """Read every file of a commit or a tree, unchanged by filters or attributes.

    Args:
        root (Path): A folder of the repository.
        rev (str): The commit or the tree.

    Returns:
        dict[str, bytes]: The content by path; that of a symbolic link is its target.

    Raises:
        ExportError: git failed, an entry is a submodule, or git does not have the content of a file.
    """
    listing = _git(root, "ls-tree", "-r", "-z", "--full-tree", rev).split(b"\0")
    entries = [entry.split(b"\t", 1) for entry in listing if entry]
    if any(meta.split()[1] != b"blob" for meta, _ in entries):
        raise ExportError("the tree holds a submodule, which is not looked into")
    ids = [meta.split()[2] for meta, _ in entries]
    out = _git(root, "cat-file", "--batch", stdin=b"".join(name + b"\n" for name in ids))
    files: dict[str, bytes] = {}
    at = 0
    for number, (_, name) in enumerate(entries):
        start = out.index(b"\n", at) + 1
        head = out[at:start].split()
        if head[1:2] != [b"blob"]:
            raise ExportError(f"git does not have the content of 1 file or more, after {number}")
        size = int(head[2])
        files[name.decode("utf-8", "surrogateescape")] = out[start : start + size]
        at = start + size + 1
    return files


def read_folder(folder: Path) -> dict[str, bytes]:
    """Read every file below a folder; the content of a symbolic link is its target."""
    return {
        path.relative_to(folder).as_posix(): (
            str(path.readlink()).encode() if path.is_symlink() else path.read_bytes()
        )
        for path in sorted(folder.rglob("*"))
        if path.is_symlink() or path.is_file()
    }


def read_archive(archive: Path) -> dict[str, bytes]:
    """Read every file of a wheel or an sdist without writing it anywhere.

    Args:
        archive (Path): A zip file or a tar file.

    Returns:
        dict[str, bytes]: The content by the path in the archive.

    Raises:
        ExportError: The file is neither, it is damaged, or it holds two files of one name, of
            which only one could be shown.
    """
    entries: list[tuple[str, bytes]] = []
    try:
        if zipfile.is_zipfile(archive):
            with zipfile.ZipFile(archive) as packed:
                entries = [
                    (i.filename, packed.read(i)) for i in packed.infolist() if not i.is_dir()
                ]
        else:
            data = archive.read_bytes()
            # Unpacked as a whole, because tarfile does not notice a cut behind the last file.
            whole = gzip.decompress(data) if data.startswith(b"\x1f\x8b") else data
            with tarfile.open(fileobj=io.BytesIO(whole)) as tar:
                entries = [(m.name, _member_bytes(tar, m)) for m in tar if not m.isdir()]
    except _UNREADABLE:
        raise ExportError("the file is no readable wheel or sdist") from None
    files = dict(entries)
    if len(files) != len(entries):
        raise ExportError("the archive holds two files of the same name")
    return files


def _member_bytes(tar: tarfile.TarFile, member: tarfile.TarInfo) -> bytes:
    """Give the content of a file in a tar archive, or the target of a link."""
    content = tar.extractfile(member) if member.isfile() else None
    return member.linkname.encode() if content is None else content.read()


def as_in_repository(
    files: Mapping[str, bytes],
    wheel_prefix: str,
) -> tuple[dict[str, bytes], bool]:
    """Name the files of a package as in the repository, so that one allowance serves both.

    Only for folders and archives. A commit is never a package, whatever files it holds: it would
    escape the list of approved files.

    Args:
        files (Mapping[str, bytes]): The content by path in the folder or archive.
        wheel_prefix (str): Where the packages of a wheel lie in the repository.

    Returns:
        tuple[dict[str, bytes], bool]: The files, and whether they are a wheel or an sdist.
    """
    if any(_WHEEL.fullmatch(path) for path in files):
        return {
            _DIST_INFO.sub(DIST_INFO, path) if _DIST_INFO.match(path) else wheel_prefix + path: data
            for path, data in files.items()
        }, True
    if "PKG-INFO" in files:
        return dict(files), True
    roots = {path.split("/", 1)[0] for path in files}
    if len(roots) == 1 and f"{(root := roots.pop())}/PKG-INFO" in files:
        return {path.removeprefix(f"{root}/"): data for path, data in files.items()}, True
    return dict(files), False


def _inflated(data: bytes) -> bytes:
    """Decompress a zlib stream as far as it goes; empty if it is none."""
    try:
        return zlib.decompressobj().decompress(data, MAX_INFLATED)
    except zlib.error:
        return b""


def _pdf_streams(data: bytes) -> Iterator[tuple[int, bytes]]:
    """Give place and content of the streams of a PDF, inflated; the last one may be cut off."""
    at = 0
    while start := _PDF_STREAM.search(data, at):
        end = data.find(b"endstream", start.end())
        at = len(data) if end < 0 else end
        yield start.start(), _inflated(data[start.end() : at])


def _png_chunks(data: bytes) -> Iterator[tuple[int, bytes]]:
    """Give place and content of the chunks of a PNG that hold no picture, inflated if packed."""
    at = len(_PNG)
    while at + 8 <= len(data):
        size = int.from_bytes(data[at : at + 4])
        chunk = data[at + 4 : at + 8 + size]
        if chunk[:4] in {b"tEXt", b"zTXt", b"iTXt", b"eXIf", b"tIME"}:
            packed = _ZLIB_START.search(chunk)
            text = _inflated(chunk[packed.start() :]) if packed else b""
            yield at, chunk[: packed.start()] + text if packed and text else chunk
        at += size + 12


def _wide_encoding(data: bytes) -> str | None:
    """Tell UTF-16 and UTF-32 by their mark, or by where the zeros of plain letters are."""
    for mark, encoding in _MARKS:
        if data.startswith(mark):
            return encoding
    places = [data[start:4000:4] for start in range(4)]
    zeros = tuple(place.count(0) > 0.7 * len(place) for place in places)
    return _WIDE.get(zeros) if len(data) > 7 else None


def _texts(data: bytes) -> Iterator[tuple[int | None, str]]:
    """Give the texts of a file. Every end of a line is a newline in them.

    Yields:
        tuple[int | None, str]: ``None`` and the file itself, in UTF-8 and in a wide encoding if it
            has one; or the line at which a compressed part begins and its content.
    """
    text = data.decode("utf-8", "replace")
    yield None, text if "\0" in text else _with_newlines(text)
    if encoding := _wide_encoding(data):
        yield None, _with_newlines(data.decode(encoding, "replace"))
    parts: Iterable[tuple[int, bytes]] = ()
    if data.startswith(b"%PDF"):
        parts = _pdf_streams(data)
    elif data.startswith(_PNG):
        parts = _png_chunks(data)
    for at, part in parts:
        yield data.count(b"\n", 0, at) + 1, part.decode("utf-8", "replace")


def _with_newlines(text: str) -> str:
    """Write each end of a line as a newline."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _metadata_pattern(path: str, data: bytes) -> re.Pattern[str] | None:
    """Give the expression for author and date in a file of this type."""
    if data.startswith(b"%PDF"):
        return _METADATA["pdf"]
    if path.endswith(".ipynb"):
        return _METADATA["notebook"]
    picture = data.startswith((_PNG, _JPEG)) or path.endswith(".svg")
    return _METADATA["xmp"] if picture else None


class _Match(NamedTuple):
    """A match in a file: its kind, its line and the text that never leaves this module."""

    kind: str
    line: int
    text: str


def _in_text(
    text: str,
    patterns: Mapping[str, list[re.Pattern[str]]],
    page: bool = False,
) -> list[_Match]:
    """Find the matches in a text; a line of a log counts as one, at the first line of the log."""
    ends = [match.start() for match in re.finditer("\n", text)]
    found = [
        _Match(kind, bisect_left(ends, match.start()) + 1, match[0])
        for kind, expressions in patterns.items()
        for expression in expressions
        for match in expression.finditer(text)
    ]
    plain = _ANSI.sub("", text)
    for expression, enough in (
        (_LOG_LINE, LOG_LINES),
        (_TOOL_LINE, PAGE_LINES if page else LOG_LINES),
    ):
        starts = [match.start() for match in expression.finditer(plain)]
        if len(starts) >= enough:
            found += [_Match("log", plain.count("\n", 0, starts[0]) + 1, "")] * len(starts)
    return found


def _in_name(path: str, settings: Settings) -> list[_Match]:
    """Find the kinds that the name of a file shows, at line 0."""
    kinds = {
        kind for kind, words in settings.patterns.items() if any(w.search(path) for w in words)
    }
    if _CREDENTIAL_NAME.search(path):
        kinds.add("credential")
    if _LOG_NAME.search(path):
        kinds.add("log")
    if path.rsplit("/", 1)[-1] in {SETTINGS_FILE, LIST_FILE}:
        kinds.add("private-file")
    return [_Match(kind, 0, "") for kind in kinds]


def _in_file(path: str, data: bytes, settings: Settings) -> list[_Match]:
    """Find everything private in a file and in its name."""
    found = _in_name(path, settings)
    if data.startswith(_PACKED):
        found.append(_Match("archive", 0, ""))
    if data.startswith(_JPEG) and b"Exif\0\0" in data:
        found.append(_Match("metadata", 1, ""))
    patterns = dict(settings.patterns)
    if data.startswith(b"%PDF") or (b"\0" in data and not _wide_encoding(data)):
        # A short number of two digits is in the bytes of every larger picture.
        del patterns["reference"]
    if _CONFIG_NAME.search(path):
        patterns["assigned-secret"] = [*patterns["assigned-secret"], _CONFIG_SECRET]
    if metadata := _metadata_pattern(path, data):
        patterns["metadata"] = [metadata]
    for start, text in _texts(data):
        matches = _in_text(text, patterns, bool(_PAGE_NAME.search(path)))
        found += [match._replace(line=start or match.line) for match in matches]
    if data.startswith(_PNG):
        for at, chunk in _png_chunks(data):
            if _PNG_PRIVATE.match(chunk):
                found.append(_Match("metadata", data.count(b"\n", 0, at) + 1, ""))
    return found


def places(path: str, data: bytes, settings: Settings) -> list[tuple[str, int]]:
    """Give kind and line of everything found in a file, allowed or not; line 0 is the whole file."""
    return sorted({(match.kind, match.line) for match in _in_file(path, data, settings)})


def shown_path(path: str, settings: Settings) -> str:
    """Give a path for the output, with ``***`` for each private part that is not allowed.

    A character that does not print is written as its number: it could clear a line of the terminal
    or turn the direction of the text.
    """
    shown = path
    for kind, expressions in settings.patterns.items():
        if (kind, path) not in settings.allowed:
            for expression in expressions:
                shown = expression.sub("***", shown)
    return "".join(
        char if char.isprintable() else char.encode("unicode_escape").decode() for char in shown
    )


def _measured(kind: str, data: bytes, matches: Iterable[_Match]) -> Allowance:
    """Give the number of the matches of a kind in a file, and the SHA-256 they stand for."""
    texts = sorted(match.text for match in matches if match.kind == kind)
    if kind in WORD_KINDS:
        data = "\0".join(texts).encode("utf-8", "surrogateescape")
    return Allowance(len(texts), digest(data))


def measure(files: Mapping[str, bytes], settings: Settings) -> dict[tuple[str, str], Allowance]:
    """Give what the files have where the settings allow something, by kind and path.

    The SHA-256 of a short private word can be guessed, so the result belongs only into the settings
    and never into the output of a job.
    """
    return {
        (kind, path): _measured(kind, files[path], _in_file(path, files[path], settings))
        for kind, path in settings.allowed
        if path in files
    }


def check(
    files: Mapping[str, bytes],
    settings: Settings,
    listed: FileList | None = None,
    package: bool = False,
) -> list[Finding]:
    """Check the files of an export.

    Args:
        files (Mapping[str, bytes]): The content by path.
        settings (Settings): The private words and the allowances.
        listed (FileList | None): The list of files; ``None`` if the export has none.
        package (bool): The files are those of a wheel or an sdist, from :func:`as_in_repository`.
            They are only a part of the repository, so neither the list nor an allowance for a file
            that is not there counts.

    Returns:
        list[Finding]: What must not go out, sorted; empty if the export is clean.
    """
    found = {path: _in_file(path, data, settings) for path, data in files.items()}
    held: set[tuple[str, str]] = set()
    findings: set[Finding] = set()
    for (kind, path), allowed in settings.allowed.items():
        if path not in files and (package or path.startswith(DIST_INFO)):
            continue
        there = _measured(kind, files.get(path, b""), found.get(path, ()))
        if there == allowed:
            held.add((kind, path))
            continue
        note = f"{kind}: expected {allowed.count}, found {there.count}"
        note += " with other content" * (there.count == allowed.count)
        findings.add(Finding("allowance", shown_path(path, settings), 0, note))
    for path, matches in found.items():
        shown = shown_path(path, settings)
        findings |= {
            Finding(kind, shown, line) for kind, line, _ in matches if (kind, path) not in held
        }
        if listed is not None and not package:
            findings |= _not_approved(path, shown, listed)
    return sorted(findings)


def _not_approved(path: str, shown: str, listed: FileList) -> set[Finding]:
    """Look for a file on the list; empty if the owner has approved it, with whatever content."""
    if path in listed.new:
        return {Finding("unapproved", shown, 0)}
    if path not in listed.approved:
        return {Finding("unlisted", shown, 0)}
    return set()


def check_commit(
    root: Path,
    commit: str,
    settings: Settings,
    listed: FileList | None,
) -> list[Finding]:
    """Check a commit as it would be sent: its files, message, author and committer.

    Args:
        root (Path): A folder of the repository.
        commit (str): The commit.
        settings (Settings): The private words, the allowances and the expected identity.
        listed (FileList | None): The list of files.

    Returns:
        list[Finding]: What must not go out, sorted. Places in the commit itself are named
            ``(commit)`` and ``(commit message)``.

    Raises:
        ExportError: git failed or ``commit`` is no commit.
    """
    raw = _git(root, "cat-file", "commit", commit).decode("utf-8", "replace")
    header, _, message = raw.partition("\n\n")
    found = {
        Finding(kind, "(commit message)", line)
        for kind, line, _ in _in_text(message, settings.patterns)
    }
    for number, line in enumerate(header.splitlines(), start=1):
        role, _, person = line.partition(" ")
        if role in {"author", "committer"} and person.rsplit(" ", 2)[0] != settings.identity:
            found.add(Finding("identity", "(commit)", number))
    return sorted([*found, *check(read_tree(root, commit), settings, listed)])


def read_private(root: Path, rev: str | None = None) -> tuple[Settings, FileList]:
    """Read the settings and the list of files.

    Args:
        root (Path): The root of the repository.
        rev (str | None): Take them from this commit; ``None`` takes the files in ``root``.

    Returns:
        tuple[Settings, FileList]: Both, ready for :func:`check`.

    Raises:
        ExportError: One of them is missing or wrong.
    """
    texts = []
    for name in (SETTINGS_FILE, LIST_FILE):
        try:
            if rev is None:
                texts.append((root / name).read_text(encoding="utf-8"))
            else:
                texts.append(_git(root, "cat-file", "blob", f"{rev}:{name}").decode())
        except (OSError, UnicodeDecodeError, ExportError):
            raise ExportError(
                f"{name} is missing; it is private, and nothing may go out without it",
            ) from None
    return load_settings(texts[0]), load_list(texts[1])


def report(findings: list[Finding]) -> str:
    """Write one line per finding and the number of each kind."""
    lines = [
        f"  {kind}: {path}" + (f":{line}" if line else "") + (f" ({note})" if note else "")
        for kind, path, line, note in findings
    ]
    counts = Counter(finding.kind for finding in findings)
    total = ", ".join(f"{kind} {number}" for kind, number in sorted(counts.items()))
    return "\n".join([*lines, f"check_export: {len(findings)} finding(s): {total or 'none'}"])


def main(argv: list[str] | None = None) -> int:
    """Check a commit, folders, wheels or sdists.

    Returns:
        int: 0 if the export is clean, 1 if there is a finding, 2 if it could not be checked.
    """
    parser = argparse.ArgumentParser(description="Look for private content in an export.")
    parser.add_argument("what", choices=["commit", "files"], help="what the targets are")
    parser.add_argument("target", nargs="+", help="a commit; or folders, wheels and sdists")
    parser.add_argument("--settings-from", metavar="REV", help="read the private files from REV")
    args = parser.parse_args(argv)
    root = Path.cwd()
    findings: list[Finding] = []
    try:
        settings, listed = read_private(root, args.settings_from)
        for target in args.target:
            if args.what == "commit":
                findings += check_commit(root, target, settings, listed)
            else:
                path = Path(target)
                files = read_folder(path) if path.is_dir() else read_archive(path)
                if not files:
                    raise ExportError("there is no file to check")
                named, package = as_in_repository(files, settings.wheel_prefix)
                findings += check(named, settings, listed, package)
    except ExportError as error:
        print(f"check_export: NOT CHECKED: {error}", file=sys.stderr)
        return 2
    except OSError:
        print("check_export: NOT CHECKED: a file cannot be read", file=sys.stderr)
        return 2
    except UNEXPECTED_ERRORS as error:
        print(f"check_export: NOT CHECKED: unexpected {type(error).__name__}", file=sys.stderr)
        return 2
    print(report(findings))
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
