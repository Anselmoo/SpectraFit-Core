"""What the documentation is built from names no commercial analysis program."""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "scripts"))

import pytest
from publish_exclusions import git_paths  # ty: ignore[import-not-found]

_SETTINGS = _ROOT / "PUBLISH_CHECK.toml"  # publish-excluded-ok: skipped where the file is missing


def _names() -> list[re.Pattern[str]]:
    """The names from the settings of the publish check, so that this file holds none."""
    if not _SETTINGS.is_file():
        pytest.skip("the private files are not published")
    patterns = tomllib.loads(_SETTINGS.read_text("utf-8"))["patterns"]["program"]
    return [re.compile(pattern) for pattern in patterns]


def _sources() -> list[str]:
    paths = git_paths(
        "ls-files",
        "-z",
        "docs",
        "zensical.toml",
        "README.md",
        "CHANGELOG.md",
        "LIMITATIONS.md",
        "python",
        cwd=_ROOT,
    )
    text = (".md", ".toml", ".py", ".json", ".js", ".html", ".txt")
    return [
        path
        for path in paths
        if path.endswith(text) and "interop/" not in path and (_ROOT / path).is_file()
    ]


def test_no_page_names_a_commercial_program() -> None:
    names = _names()
    sources = _sources()
    assert "docs/reference/models/index.md" in sources
    found = [
        f"{path}:{number}"
        for path in sources
        for number, line in enumerate((_ROOT / path).read_text("utf-8").splitlines(), start=1)
        if any(name.search(line) for name in names)
    ]
    assert found == []
