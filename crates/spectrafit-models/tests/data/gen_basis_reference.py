r"""Generate the reference values of the kernels ``chebyshev`` and ``bspline``.

Writes ``basis_reference.csv``. A line starts with the kind and holds the constants
(the domain or the knots), the coefficients, $x$, the value and the slope, the lists with
spaces between the numbers. The values are those of ``numpy.polynomial.Chebyshev`` and of
``scipy.interpolate.BSpline`` with the first and the last knot repeated four times, inside the
domain, at its ends, at the knots and outside.

Run from the repository root:

    uv run python crates/spectrafit-models/tests/data/gen_basis_reference.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.polynomial import Chebyshev
from scipy.interpolate import BSpline

DOMAINS = ((-1.0, 1.0), (7100.0, 7250.0), (-3e-3, 2e-3))
KNOTS = (
    np.linspace(0.0, 11.0, 12),
    np.array([-2.0, -1.9, 0.3, 1.0, 1.7, 5.0]),
    np.array([7100.0, 7250.0]),
)


def main() -> None:
    """Write the CSV."""
    rng = np.random.default_rng(3)
    lines = ["kind,constants,coefficients,x,value,slope"]

    def add(kind: str, constants: np.ndarray, curve: object, x: np.ndarray, c: np.ndarray) -> None:
        lists = [" ".join(repr(float(v)) for v in values) for values in (constants, c)]
        slope = curve.deriv() if kind == "chebyshev" else curve.derivative()
        lines.extend(
            f"{kind},{lists[0]},{lists[1]},{float(p)!r},{float(curve(p))!r},{float(slope(p))!r}"
            for p in x
        )

    for low, high in DOMAINS:
        x = low + (high - low) * np.linspace(-0.05, 1.05, 23)
        for terms in (1, 2, 11):
            c = rng.normal(size=terms)
            add("chebyshev", np.array([low, high]), Chebyshev(c, domain=[low, high]), x, c)
    for knots in KNOTS:
        c = rng.normal(size=len(knots) + 2)
        spline = BSpline(np.r_[[knots[0]] * 3, knots, [knots[-1]] * 3], c, 3)
        length = knots[-1] - knots[0]
        x = np.r_[knots, knots[0] + length * np.linspace(-0.05, 1.05, 23)]
        add("bspline", knots, spline, x, c)
    Path(__file__).with_name("basis_reference.csv").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
