"""The ``known_sigma`` noise model is named where a reader looks for it."""

from __future__ import annotations

from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "relative",
    ["ARCHITECTURE.md", "python/spectrafit_core/result.py", "CHANGELOG.md"],
)
def test_known_sigma_is_named(relative: str) -> None:
    assert "known_sigma" in (_ROOT / relative).read_text(encoding="utf-8")
