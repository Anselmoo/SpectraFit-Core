r"""Generate the SciPy reference of the interpolated curve, ``reference_curve.csv``.

Each block is one table with the value and the slope of ``scipy.interpolate.PchipInterpolator``
at points between its positions, at the positions and, with ``extrapolate=True``, outside.
The tables cover equal and unequal spacing, plateaus, extrema, two and three points, an end slope
that is cut in each of the two ways, and values of any size.

Run from the repository root:

    uv run --with scipy python crates/spectrafit-models/tests/data/gen_reference_curve.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

rng = np.random.default_rng(20)
grid = np.linspace(-6.0, 6.0, 25)
TABLES = {
    "peak": (grid, np.exp(-0.5 * grid**2)),
    "two_points": (np.array([1.0, 3.0]), np.array([2.0, -1.0])),
    "three_points": (np.array([0.0, 1.0, 3.0]), np.array([0.0, 1.0, 1.5])),
    "end_slope_zero": (np.array([0.0, 1.0, 2.0, 3.0]), np.array([0.0, 0.1, 5.0, 5.1])),
    "end_slope_cut": (np.array([0.0, 1.0, 1.1, 2.0]), np.array([0.0, 1.0, -9.0, -9.5])),
    "plateau": (np.arange(7.0), np.array([0.0, 0.0, 1.0, 1.0, 1.0, -2.0, -2.0])),
    "random": (np.cumsum(rng.uniform(0.01, 2.0, 30)), rng.normal(size=30)),
    "large": (7000.0 + np.cumsum(rng.uniform(0.1, 1.0, 20)), 1e8 * rng.normal(size=20)),
    "small": (1e-9 * np.cumsum(rng.uniform(0.1, 1.0, 20)), 1e-12 * rng.normal(size=20)),
}


def main() -> None:
    """Write the CSV next to this file."""
    lines = [
        "# scipy.interpolate.PchipInterpolator, by gen_reference_curve.py",
        "table,row,x,value,slope",
    ]
    for name, (x, y) in TABLES.items():
        lines += [f"{name},knot,{a!r},{b!r}," for a, b in zip(x.tolist(), y.tolist(), strict=True)]
        curve = PchipInterpolator(x, y, extrapolate=True)
        step = (x[-1] - x[0]) / 10
        points = np.concatenate([x[:-1] + f * np.diff(x) for f in (0.0, 0.21, 0.5, 0.83)])
        points = np.concatenate([points, x[-1:], [x[0] - step, x[-1] + step]])
        rows = zip(points.tolist(), curve(points).tolist(), curve(points, 1).tolist(), strict=True)
        lines += [f"{name},point,{a!r},{b!r},{c!r}" for a, b, c in rows]
    Path(__file__).with_name("reference_curve.csv").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
