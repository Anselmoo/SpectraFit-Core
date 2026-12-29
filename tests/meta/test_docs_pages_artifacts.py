"""The pages workflow publishes no file from a run of a pull request.

``docs-pages.yml`` takes finished files from other workflow runs. A run of a pull request, also one
from a fork, can carry a file with the right name and any content. A branch name does not tell the
two apart, since a branch of a fork can be called ``main`` too. So every search has to name the
event of the run, and every download the artifact.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_TEXT = (Path(__file__).resolve().parents[2] / ".github/workflows/docs-pages.yml").read_text(
    encoding="utf-8",
)
_BY_OPTION = re.compile(r"--event (push|schedule|workflow_dispatch)\b")
_IN_QUERY = '(.event=="schedule" or .event=="workflow_dispatch")'


def _commands(text: str, name: str) -> list[str]:
    """Every call of ``name`` with its continued lines; comments do not count."""
    code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    joined = re.sub(r"\\\n\s*", "", code)
    return [line for line in joined.splitlines() if name in line]


def _open_searches(text: str) -> list[str]:
    """The searches for a run that a pull request can match."""
    return [
        line
        for line in _commands(text, "gh run list")
        if "--branch main" not in line or not (_BY_OPTION.search(line) or _IN_QUERY in line)
    ]


def _open_downloads(text: str) -> list[str]:
    """The downloads that take every artifact of a run."""
    return [
        line
        for line in _commands(text, "gh run download")
        if not re.search(r"--(name|pattern) ", line)
    ]


def test_every_search_and_download_is_narrow() -> None:
    assert len(_commands(_TEXT, "gh run list")) == 4
    assert len(_commands(_TEXT, "gh run download")) == 2
    assert _open_searches(_TEXT) == []
    assert _open_downloads(_TEXT) == []


@pytest.mark.parametrize(
    ("part", "count"),
    [(" --event push", 1), (" --event workflow_dispatch", 1), (f" and {_IN_QUERY}", 2)],
)
def test_a_search_without_its_filter_is_found(part: str, count: int) -> None:
    assert _TEXT.count(part) == count
    assert len(_open_searches(_TEXT.replace(part, ""))) == count


def test_a_download_without_its_name_is_found() -> None:
    part = "--pattern 'coverage-atlas-fused-*' "
    assert _TEXT.count(part) == 1
    assert len(_open_downloads(_TEXT.replace(part, ""))) == 1
