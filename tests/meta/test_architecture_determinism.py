"""Both architecture pages state what is reproducible to the last bit, and what is not."""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PAGES = ("ARCHITECTURE.md", "docs/contributor-guide/architecture.md")


def _section(page: str) -> str:
    text = (ROOT / page).read_text(encoding="utf-8")
    head = "\n## Numerical determinism\n"
    assert text.count(head) == 1, page
    return text.split(head)[1].split("\n## ")[0]


@pytest.mark.parametrize("page", PAGES)
def test_the_section_states_both_promises_and_the_reasons(page: str) -> None:
    section = _section(page)
    assert "bit for bit" in section
    assert "$10^{-10}$" in section
    assert "$10^{-3}$ of its standard error" in section
    for reason in ("faer", "libm", "vvexp"):
        assert reason in section, reason


def test_the_two_pages_say_the_same() -> None:
    assert _section(PAGES[0]) == _section(PAGES[1])
