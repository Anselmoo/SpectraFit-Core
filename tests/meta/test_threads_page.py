"""The page on threads and processes states the sizing rule and is in the navigation."""

from __future__ import annotations

import tomllib
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_PAGE = "contributor-guide/threads-and-processes.md"


def test_the_page_states_the_sizing_rule() -> None:
    text = (_ROOT / "docs" / _PAGE).read_text(encoding="utf-8")
    assert "processes x threads <= cores" in text


def test_the_page_is_in_the_navigation() -> None:
    nav = tomllib.loads((_ROOT / "zensical.toml").read_text(encoding="utf-8"))["nav"]

    def targets(entry: object) -> list[str]:
        match entry:
            case str():
                return [entry]
            case list():
                return [target for item in entry for target in targets(item)]
            case dict():
                return [target for item in entry.values() for target in targets(item)]
            case _:
                return []

    assert _PAGE in targets(nav)
