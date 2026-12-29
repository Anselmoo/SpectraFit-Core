"""Small and large numbers in the text of the pages are written as powers of ten, not as ``1e-8``.

Code keeps its own notation: a code block, and a code span that holds more than the bare number.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GENERATED = ("docs/reference/rust/", "docs/reference/nist-strd", "docs/performance/")
"""Written by a build, so they are absent or stale in a checkout."""
PAGES = sorted(
    page
    for page in ((ROOT / "docs").rglob("*.md"))
    if not page.relative_to(ROOT).as_posix().startswith(GENERATED)
)
CODE = re.compile(
    r"^---\n.*?\n---\n|^ *(```|~~~).*?^ *\1|<!--.*?-->|\$[^$\n]+\$",
    re.DOTALL | re.MULTILINE,
)
SPAN = re.compile(r"`([^`\n]*)`")
NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?e[-+]?\d+(?![\w.]*\w)")


def _found(text: str) -> list[str]:
    text = CODE.sub("", text)
    text = SPAN.sub(lambda m: m[1] if NUMBER.fullmatch(m[1]) else "", text)
    return NUMBER.findall(text)


@pytest.mark.parametrize("page", [ROOT / "LIMITATIONS.md", *PAGES], ids=lambda p: p.stem)
def test_no_page_writes_a_power_of_ten_as_code(page: Path) -> None:
    assert _found(page.read_text(encoding="utf-8")) == [], r"write $10^{-8}$ instead of 1e-8"


def test_the_search_leaves_code_alone() -> None:
    text = "at 1e-8, `2.5e-7` and `tol=1e-9`, $10^{-3}$\n```python\nx = 1e-4\n```\n"
    assert _found(text) == ["1e-8", "2.5e-7"]
