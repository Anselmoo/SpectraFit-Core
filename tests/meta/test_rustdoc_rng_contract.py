"""The documented draw order of the global solver stays in its rustdoc.

The random stream of ``solver="global"`` is reproducible only if its draw
order is known. ``solve_global``'s doc comment states it: population init,
then per generation pick3, mutation and the crossover mask. This test reads
that doc comment from the source and checks the steps are named in order.
"""

from __future__ import annotations

import re
from pathlib import Path

_GLOBAL = Path(__file__).resolve().parents[2] / "crates" / "spectrafit-solver" / "src" / "global.rs"
_STEPS = ("population init", "pick3", "mutation", "crossover mask")


def _solve_global_doc(text: str) -> str:
    match = re.search(r"((?:^///[^\n]*\n)+)pub fn solve_global\(", text, flags=re.MULTILINE)
    assert match is not None, "solve_global has no doc comment"
    return match.group(1)


def _missing_or_unordered(doc: str) -> list[str]:
    """Steps that are absent, or present but out of the documented order."""
    problems = [step for step in _STEPS if step not in doc]
    if not problems:
        positions = [doc.index(step) for step in _STEPS]
        if positions != sorted(positions):
            problems.append("order")
    return problems


def test_solve_global_doc_names_the_draw_order() -> None:
    doc = _solve_global_doc(_GLOBAL.read_text(encoding="utf-8"))
    assert _missing_or_unordered(doc) == []


def test_the_check_rejects_a_missing_or_reordered_step() -> None:
    """Self-test on altered copies of the real doc comment."""
    doc = _solve_global_doc(_GLOBAL.read_text(encoding="utf-8"))
    assert _missing_or_unordered(doc.replace("crossover mask", "crossover")) == ["crossover mask"]
    reordered = "/// crossover mask, mutation, pick3, population init\n"
    assert _missing_or_unordered(reordered) == ["order"]
