"""Write the review of ``scripts/publish_approval.py`` as one HTML page.

The page has the decisions first: files that would become public and places the check has found.
The changed files follow by topic, each with its difference folded in, and the command that approves
stands at the end. It loads nothing and runs no script, and every text from a file is escaped, so
a page of the documentation cannot act in it. The page holds content that may be private: it is for
the owner and never for a job.
"""

from __future__ import annotations

import base64
import html
from collections.abc import Iterable
from typing import NamedTuple

TOPICS = (
    ("Engine and Python package", ("crates/", "python/spectrafit_core/", "Cargo")),
    ("Benchmark and report", ("python/oracles/", "benchmark/", "reproducibility/", "web/")),
    ("Release, CI and scripts", (".github/", ".gitlab", "scripts/", ".pre-commit", "pyproject")),
    ("Tests", ("tests/",)),
    ("Documentation and texts", ("docs/", "overrides/", "README", "CHANGELOG", "LIMITATIONS")),
)
"""The heading of each topic and how its paths begin; the first that fits counts."""

OTHER = "Everything else"
"""The topic of a path that fits no other."""

KINDS = {
    "host": "name or address of an internal machine",
    "credential": "possible password, key or token",
    "assigned-secret": "possible password in the code",
    "reference": "number of a private tracker",
    "repository": "name of a private repository",
    "program": "name of a program",
    "home-path": "path in a home directory",
    "session-link": "link to a private conversation",
    "log": "log or record of a session",
    "metadata": "author or date in a file",
    "archive": "packed file, which is not looked into",
}
"""What a kind of finding means, in the words of the page."""

_PICTURES = {".png": "png", ".jpg": "jpeg", ".jpeg": "jpeg", ".gif": "gif", ".webp": "webp"}
_PICTURE_BYTES = 2_000_000
_CONTEXT = 2


class Place(NamedTuple):
    """A place that the check has found.

    Attributes:
        kind (str): The kind of the finding.
        line (int): Its line; 0 for the name or the whole file.
        known (bool): There is an exception for it, which has to be renewed.
    """

    kind: str
    line: int
    known: bool


class Entry(NamedTuple):
    """A file of the review.

    Attributes:
        path (str): Its path as it may be shown.
        new (bool): It would become public for the first time.
        places (tuple[Place, ...]): What the owner has to look at in it.
        dropped (tuple[str, ...]): The kinds whose exception has become needless.
        diff (str): The difference to the approved content; of a new file its whole content.
        data (bytes): Its content.
        note (str): A sentence on what changed, from its author.
    """

    path: str
    new: bool
    places: tuple[Place, ...]
    dropped: tuple[str, ...]
    diff: str
    data: bytes
    note: str

    @property
    def decides(self) -> bool:
        """Tell whether the owner has to decide on this file."""
        return bool(self.new or self.places or self.dropped)


def topic(path: str) -> str:
    """Give the heading under which a path stands."""
    return next((name for name, starts in TOPICS if path.startswith(starts)), OTHER)


def _printable(text: str) -> str:
    """Escape a text, and write characters that turn or hide it as their number."""
    return html.escape(
        "".join(
            char if char.isprintable() or char == "\t" else char.encode("unicode_escape").decode()
            for char in text
        ),
    )


def _lines(text: str) -> list[str]:
    return text.replace("\r\n", "\n").split("\n")


def _found(entry: Entry) -> str:
    """Show the lines around each place, with the line itself marked."""
    lines = _lines(entry.data.decode("utf-8", "replace"))
    parts = []
    for kind, number, known in sorted(set(entry.places), key=lambda place: (place.line, place)):
        what = KINDS.get(kind, kind)
        state = "known exception, to be renewed" if known else "not allowed yet"
        where = f"line {number}" if number else "the file itself"
        parts.append(f"<p class=why><b>{_printable(what)}</b>, {where} ({state})</p>")
        if number and number <= len(lines) and b"\0" not in entry.data:
            shown = []
            first = max(1, number - _CONTEXT)
            for at in range(first, min(len(lines), number + _CONTEXT) + 1):
                text = f"{at:>5}  {_printable(lines[at - 1][:400])}"
                shown.append(f"<mark>{text}</mark>" if at == number else f"<i>{text}</i>")
            parts.append(f"<pre>{''.join(shown)}</pre>")
    for kind in entry.dropped:
        what = _printable(KINDS.get(kind, kind))
        parts.append(f"<p class=why><b>{what}</b>: gone, so its exception is removed</p>")
    return "".join(parts)


def _picture(entry: Entry) -> str:
    """Show a picture, since its difference says nothing."""
    suffix = "." + entry.path.rsplit(".", 1)[-1].lower()
    if suffix not in _PICTURES or len(entry.data) > _PICTURE_BYTES:
        return ""
    data = base64.b64encode(entry.data).decode()
    return f'<img alt="the new picture" src="data:image/{_PICTURES[suffix]};base64,{data}">'


def _difference(diff: str) -> str:
    """Colour the lines of a difference; its head only repeats the name of the file."""
    body = _lines(diff.rstrip("\n"))
    start = next((at for at, line in enumerate(body) if line.startswith("@@")), 0)
    names = {"+": "ins", "-": "del"}
    shown = []
    for line in body[start:]:
        text = _printable(line) or " "
        if line.startswith("@@"):
            shown.append(f"<b>{text}</b>")
        else:
            tag = names.get(line[:1], "i")
            shown.append(f"<{tag}>{text}</{tag}>")
    return f"<pre>{''.join(shown)}</pre>"


def _entry(entry: Entry) -> str:
    """Write one file."""
    body = _lines(entry.diff)
    plus = sum(line.startswith("+") and not line.startswith("+++ ") for line in body)
    minus = sum(line.startswith("-") and not line.startswith("--- ") for line in body)
    size = f"{plus} lines" if entry.new else f"+{plus} &minus;{minus}"
    label = "Show the whole file" if entry.new else "Show the changes"
    note = f"<p>{_printable(entry.note)}</p>" if entry.note else ""
    return (
        f"<article><h3>{_printable(entry.path)}</h3>{note}{_found(entry)}{_picture(entry)}"
        f"<details><summary>{label} <span>{size}</span></summary>"
        f"{_difference(entry.diff)}</details></article>"
    )


def _section(title: str, text: str, entries: Iterable[Entry]) -> str:
    parts = "".join(_entry(entry) for entry in entries)
    return f"<section><h2>{title}</h2><p>{text}</p>{parts}</section>" if parts else ""


STYLE = """
:root{color-scheme:light dark;--bg:light-dark(#fff,#0a0d18);--ink:light-dark(#10131f,#e8ebf7);
--soft:light-dark(#eef2ff,#151b30);--line:light-dark(#c9d2f2,#2c3659);--add:light-dark(#dcf5e3,#12351f);
--gone:light-dark(#fde2e0,#43191a);--mark:light-dark(#ffe58a,#6b5200)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Inter,system-ui,sans-serif;overflow-x:clip}
header,main{padding:28px max(5vw,16px,calc(50vw - 540px))}header{background:#1240e0;color:#fff}
h1{font-size:clamp(28px,5vw,42px);line-height:1.1;margin-block:0 12px}h2{font-size:24px;margin:40px 0 4px}
h3{font:600 16px/1.4 ui-monospace,Menlo,monospace;overflow-wrap:anywhere;margin:0}
p{max-width:70ch;margin-block:6px}article{border-top:1px solid var(--line);padding:14px 0}
pre{overflow-x:auto;background:var(--soft);padding:10px 0;margin:8px 0;font:13px/1.5 ui-monospace,Menlo,monospace}
pre>*{display:block;width:max-content;min-width:100%;padding:0 12px;white-space:pre;font-style:normal;text-decoration:none}
ins{background:var(--add)}del{background:var(--gone)}mark{background:var(--mark);color:inherit}
summary{cursor:pointer;padding:10px 0}summary span{opacity:.75;margin-left:8px}
img{max-width:100%;background:#fff;margin-top:8px}.command{user-select:all;white-space:pre-wrap;padding:14px;overflow-wrap:anywhere}
"""


def render(
    commit: str,
    entries: list[Entry],
    gone: list[str],
    command: str | None,
    intro: str = "",
) -> str:
    """Write the page.

    Args:
        commit (str): The full number of the commit that is looked at.
        entries (list[Entry]): The files that are new, changed or have a finding.
        gone (list[str]): Approved paths that the commit no longer publishes.
        command (str | None): What approves the commit; ``None`` if a finding has to be repaired first.
        intro (str): A text of the author at the top; an empty line begins a paragraph.

    Returns:
        str: One HTML document without a script and without anything to load.
    """
    decide = sorted((e for e in entries if e.decides), key=lambda e: (not e.places, e.path))
    other = [entry for entry in entries if not entry.decides]
    found = sum(bool(e.places or e.dropped) for e in decide)
    new = sum(entry.new for entry in decide)
    title = f"{len(decide)} files need your decision" if decide else "Nothing needs your decision"
    title = title.replace("1 files need", "1 file needs")
    topics = [name for name, _ in TOPICS] + [OTHER]
    sections = "".join(
        _section(name, "", sorted(e for e in other if topic(e.path) == name)) for name in topics
    )
    if command:
        end = f"<p>Run this in a terminal. It asks once more.</p><pre class=command>{_printable(command)}</pre>"
    elif decide:
        end = "<p>A place that is not allowed has to be repaired first, or needs an exception with a reason.</p>"
    else:
        end = "<p>There is nothing to approve.</p>"
    left = "".join(f"<li>{_printable(path)}</li>" for path in gone)
    texts = "".join(f"<p>{_printable(part)}</p>" for part in intro.split("\n\n") if part.strip())
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Publish review</title>
<meta name="claude:search" content="Review of the files of one commit before they are published. Lists the files that need a decision first, then the changed files by topic with their differences folded in, and the command that approves them.">
<meta name="viewport" content="width=device-width,initial-scale=1"><style>{STYLE}</style></head><body>
<header><h1>{title}</h1><p>{found} with a place to look at, {new} that would become public for the first time.
{len(other)} changed files are public already and pass without you, because the check for internal content found nothing in them.</p>
<p>Commit {_printable(commit)}</p></header><main>{texts}
{_section("Your decision", "Files with a marked place come first, then the new files.", decide)}
<section><h2>Changed files, for information</h2>
<p>The sentence under a name is from the author of the change and not a result of the check.</p></section>{sections}
{f"<section><h2>No longer published</h2><ul>{left}</ul></section>" if left else ""}
<section><h2>Approve</h2>{end}</section></main></body></html>
"""
