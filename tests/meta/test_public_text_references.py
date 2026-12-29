"""No published file names an entry of the private tracker.

A public reader cannot open such an entry, so the text has to give the reason itself. The search
is narrow on purpose: numbers of issues and merge requests, and the ids whose form nothing else in
this repository has. It does not find a label of a letter and a number alone, such as X98 or Y99,
which could as well be a variable, nor "!9" with a single digit, nor "issue 98" with a blank.
Files for agents (``.claude/`` and ``CLAUDE.md``), lock files, minified files and commit messages
are not read.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from publish_exclusions import git_paths, is_published

_REFERENCE = re.compile(
    r"""
      (?<![\w&\#/{]) \#[1-9]\d{1,3} (?![\w-])                # an issue; one digit counts cases
    | \b [A-Za-z]\w*-[\w-]*\w \#[1-9]\d{1,3} (?![\w-])          # an issue of a named repository
    | (?<!\w) MRs?\ ?!?[1-9]\d* \b                            # a merge request
    | (?<![\w!\\]) ![1-9]\d+ \b                              # the same, two digits without the letters
    | \b [Mm]erge\ [Rr]equests?\ !?[1-9]\d* \b
    | / (?:issues|merge_requests|work_items) /[1-9]\d+ \b               # the address of either
    | (?<![A-Za-z]) [Ii]ssue[_-]?[1-9]\d{1,3} (?!\d)         # an issue in a name
    | \b (?:REQ-[A-Z]+-|ADR[\ -])\d+[a-z]? \b                     # requirements and decisions
    | \b (?:Task\ \d+\.\d+|Plan\ [A-Z]\d+) \b                # steps of a plan
    | \b (?:EF-[A-Z]+|ARCH|COV|GOV|SL|SP)-\d+ \b             # findings and plans
    | \b sf-[a-z0-9]{3}\.\d+ \b                              # tasks
    | \b [Aa]udit\ F\d+ \b | \b user-confirmed \b             # notes from the work
    """,
    re.VERBOSE,
)
_GAP = r"[ ]* \n? [ ]* (?:[\#/*]+[ ]*)?"
_RUN = re.compile(
    rf"""
      \b pipelines? :? {_GAP} (?:id:?[ ]*)? [`(]? \#? \d{{5,}} \b         # a run of the private CI
    | \b jobs? :? {_GAP} (?:id:?[ ]*)? [`(]? \#? \d{{6,}} \b
    | \( \d{{6}} (?:, {_GAP} \d{{6}})+ \)                              # several, without the word
    """,
    re.VERBOSE | re.IGNORECASE,
)
"""Forms that a comment also breaks over two lines."""
_COLOUR = re.compile(r"""(["'])#\d{3}\1""")
"""A colour of three digits in the code of the web UI."""

_NO_TEXT = (".lock", ".min.js")
"""Generated files."""

_OTHER_HASH = (".css", ".svg", ".tex")
"""Files in which ``#`` starts a colour or a macro argument; every other form is searched."""

_ALLOWED: dict[str, set[str]] = {
    # Public pull requests on GitHub.
    ".github/workflows/claude-code-review.yml": {"#52"},
    "tests/meta/test_ci_workflows.py": {"#11"},
    # Numbers in the model catalogue and in the name of a benchmark case.
    "python/oracles/models.py": {"#10"},
    "tests/audit/test_audit_saturation_marker.py": {"#10"},
}


def references(path: str, text: str) -> list[tuple[int, str]]:
    """Find the references to the private tracker in a file and in its name.

    Args:
        path: The path of the file in the repository.
        text: The content of the file.

    Returns:
        The number of the line, 0 for the name of the file, and the reference.
    """
    if path.endswith(_NO_TEXT):
        return []
    if path.endswith(_OTHER_HASH):
        text = text.replace("#", " ")
    if path.startswith("web/"):
        text = _COLOUR.sub("", text)
    allowed = _ALLOWED.get(path, set())
    found = [
        (number, match[0])
        for number, line in enumerate([path, *text.splitlines()])
        for match in _REFERENCE.finditer(line)
        if match[0] not in allowed
    ]
    return found + [
        (text.count("\n", 0, m.start()) + 1, m[0])
        for m in _RUN.finditer(text)
        if m[0] not in allowed
    ]


def _published_texts() -> dict[str, str]:
    """The published text files of the checkout, without this one and those for agents."""
    own = Path(__file__).relative_to(ROOT).as_posix()
    texts: dict[str, str] = {}
    for path in git_paths("ls-files", "-z", cwd=ROOT):
        if path in {own, "CLAUDE.md"} or path.startswith(".claude/") or not is_published(path):
            continue
        content = (ROOT / path).read_bytes() if (ROOT / path).is_file() else b"\0"
        if b"\0" not in content:
            texts[path] = content.decode("utf-8", errors="replace")
    return texts


@pytest.fixture(scope="module")
def published() -> dict[str, str]:
    try:
        return _published_texts()
    except (FileNotFoundError, subprocess.CalledProcessError):
        pytest.skip("needs a git checkout")


def test_no_published_file_names_the_private_tracker(published: dict[str, str]) -> None:
    assert len(published) > 1000
    found = [
        f"{path}:{number}: {reference}"
        for path, text in published.items()
        for number, reference in references(path, text)
    ]
    assert not found, "write the reason instead of the reference:\n" + "\n".join(found)


def test_every_allowed_reference_is_still_there(published: dict[str, str]) -> None:
    unused = {
        path: gone
        for path, allowed in _ALLOWED.items()
        if (gone := allowed - set(_REFERENCE.findall(published[path])))
    }
    assert not unused


@pytest.mark.parametrize(
    "reference",
    [
        "#10",
        "#98",
        "#9999",
        "some-project#98",
        "MR !7",
        "MR 998",
        "merge request 998",
        "!998",
        "/issues/98",
        "/work_items/98",
        "Some-Project#98",
        "MR998",
        "MRs 998",
        "Merge Request 998",
        "ADR 98",
        "/merge_requests/998",
        "issue987",
        "issue_12",
        "Issue-987",
        "EF-XX-99",
        "GOV-99",
        "pipeline 998877",
        "pipelines 998877",
        "pipeline #998877",
        "pipeline id 998877",
        "pipeline\n  # 998877",
        "PIPELINE 998877",
        "Pipeline ID: 998877",
        "pipeline (998877",
        "pipeline `998877",
        "(998877,\n# 998878)",
        "(998877, 998878)",
        "job 9988776",
        "audit F99",
        "REQ-XY-18",
        "ADR-12",
        "Task 9.9",
        "Plan Z9",
        "sf-abc.99",
    ],
)
@pytest.mark.parametrize("line", ["{}", "since {}: x", "// a ({}, b)", '"{}"'])
def test_a_reference_is_found(line: str, reference: str) -> None:
    assert references("a.py", "first\n" + line.format(reference)) == [(2, reference)]


def test_an_issue_in_the_name_of_a_file_or_a_function_is_found() -> None:
    assert references("tests/test_issue987_x.py", "def test_issue987") == [
        (0, "issue987"),
        (1, "issue987"),
    ]


@pytest.mark.parametrize(
    ("path", "text"),
    [
        ("a.py", "case #1, color #1a2b3c, #10ab, &#160; and x#12"),
        ("a.py", "#12345 and #0123"),
        ("a.md", "[text](page.md#10-steps) and (#10-steps)"),
        ("a.yml", "opens an issue 30 days before; rust-lang/rust issue 161441"),
        ("a.py", "CX-012, EZ-010, SHA-256, ISO-8859, GRASP-12"),
        ("web/src/a.ts", "color: \"#888\", soft: '#444'"),
        ("web/src/a.css", "color: #888;"),
        ("a.md", r"$\exp\!2x$ and x !2, ![1](a.png), a != 10"),
        ("a.py", "Task 4 of 5, plan C, the issue 30, a merge request"),
        ("a.py", "a pipeline\n\n100000 points; the jobs\n\n200000 rows"),
    ],
)
def test_what_only_looks_like_a_reference_passes(path: str, text: str) -> None:
    assert references(path, text) == []


@pytest.mark.parametrize("path", ["web/src/a.css", "a.svg", "a.tex"])
def test_a_file_with_colours_is_searched_for_every_other_form(path: str) -> None:
    assert references(path, "color: #888; /* MR !7, Task 9.9 */") == [(1, "MR !7"), (1, "Task 9.9")]


def test_only_a_quoted_colour_of_the_web_ui_is_exempt() -> None:
    assert references("web/src/a.ts", "see #888") == [(1, "#888")]
    assert references("a.py", 'issue="#888"') == [(1, "#888")]
