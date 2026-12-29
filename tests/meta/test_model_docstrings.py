"""What a user has to know before fitting a shape stands in the docstring of its factory."""

from __future__ import annotations

import inspect
import re

from spectrafit_core import hill, logarithmic, sinusoid


def _text(factory: object) -> str:
    """The docstring in one line, so that a phrase may run over a line break."""
    return re.sub(r"\s+", " ", inspect.getdoc(factory) or "")


def test_hill_docstring_states_rule() -> None:
    text = _text(hill)
    assert re.search(r"For \$x \\le 0\$ the value is the limit", text)
    assert "constant for the base this is the Hill equation with four parameters" in text


def test_logarithmic_docstring_states_domain() -> None:
    text = _text(logarithmic)
    assert "x + x_off > 0" in text
    assert re.search(r"Outside it the value and every derivative are NaN", text)


def test_sinusoid_docstring_states_identifiability() -> None:
    text = _text(sinusoid)
    assert re.search(r"``\(A, phi\)`` and ``\(-A, phi \+ pi\)``, are the same curve", text)
    assert "``(A, omega, phi)`` and ``(-A, -omega, -phi)``" in text
    assert re.search(r"``omega`` to 0\).*degenerate", text)
    assert re.search(r"centre \$x\$ first", text)
