r"""The solver and graph calls of the fit and evaluation bindings run inside ``enter_core``.

``test_panic_boundary.py`` checks that each binding *has* an ``enter_core``
call. A solve moved in front of that call would pass it while holding the GIL
and escaping the panic boundary. Here every ``spectrafit_solver::`` and
``spectrafit_graph::`` path in a binding's body has to lie between the
parentheses of ``enter_core(...)``.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_LIB = Path(__file__).resolve().parents[3] / "crates" / "spectrafit-core" / "src" / "lib.rs"
_BINDINGS = (
    "fit",
    "fit_arrays",
    "fit_arrays_numpy",
    "fit_arrays_batch",
    "fit_multistart_arrays",
    "evaluate",
    "evaluate_components",
)
_CALL = re.compile(r"spectrafit_(?:solver|graph)::\w+")


def _body(source: str, name: str) -> str:
    """Text of the free function ``name``, without its line comments."""
    start = re.search(rf"^fn {name}\b", source, flags=re.MULTILINE)
    assert start is not None, name
    text = source[start.start() : source.index("\n}\n", start.start())]
    return re.sub(r"//[^\n]*", "", text)


def _calls_outside(body: str) -> tuple[list[str], list[str]]:
    """Engine paths ``(outside, inside)`` the argument list of ``enter_core(``."""
    opening = body.index("enter_core(py") + len("enter_core")
    depth, end = 0, len(body)
    for end in range(opening, len(body)):
        match body[end]:
            case "(":
                depth += 1
            case ")":
                depth -= 1
                if depth == 0:
                    break
    outside = _CALL.findall(body[:opening]) + _CALL.findall(body[end:])
    return outside, _CALL.findall(body[opening:end])


@pytest.mark.parametrize("name", _BINDINGS)
def test_engine_calls_sit_inside_enter_core(name: str) -> None:
    if not _LIB.is_file():
        pytest.skip("crate source not available")
    outside, inside = _calls_outside(_body(_LIB.read_text(encoding="utf-8"), name))
    assert inside, f"{name} has no engine call inside enter_core"
    assert outside == []


def test_the_check_finds_a_call_moved_in_front() -> None:
    bad = "fn fit() {\n    spectrafit_solver::fit(&g);\n    enter_core(py, || { x() })\n}"
    assert _calls_outside(bad) == (["spectrafit_solver::fit"], [])
