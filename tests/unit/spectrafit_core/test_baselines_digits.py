r"""How many digits a smooth baseline has at a large stiffness $\lambda$, and for data of any size.

The condition number of the equations grows with $16 \lambda / \min w$, so for a large $\lambda$ double
precision is not enough to solve them. The reference repeats the fits of each method with
the equations solved in 60 digits or more.
"""

from __future__ import annotations

from decimal import Decimal, localcontext

import numpy as np
import pytest
from numpy.typing import NDArray
from spectrafit_core.baselines import (
    Airpls,
    Arpls,
    Asls,
    BaselineSpec,
    Modpoly,
    Morphological,
    RollingBall,
    Snip,
    baseline,
)
from spectrafit_core.exceptions import EngineError

type Floats = NDArray[np.float64]
type Smooth = Asls | Airpls | Arpls

SMOOTH: list[type[Smooth]] = [Asls, Airpls, Arpls]
NAMES = [method.__name__ for method in SMOOTH]
# Of the largest value of the data. Fixed before the first run.
TOLERANCE = 1e-9


def _spectrum(points: int) -> Floats:
    """A peak on a curved background with noise of 0.2; the values lie between 20 and 45."""
    u = np.linspace(-1.0, 1.0, points)
    curve = 30.0 + 4.0 * u - 3.0 * u**2 + 2.0 * np.sin(3.0 * u)
    peak = 8.0 * np.exp(-0.5 * ((u - 0.1) / 0.03) ** 2)
    return curve + peak + np.random.default_rng(3).normal(0.0, 0.2, points)


def _solve(weights: Floats, y: Floats, lam: float, digits: int) -> Floats:
    """The smooth curve, from the band Cholesky factor of its equations in decimal numbers."""
    n = y.size
    difference = (1, -2, 1)
    with localcontext(prec=digits):
        stiff = Decimal(lam)
        w = [Decimal(v) for v in weights.tolist()]
        rows = [[w[i], Decimal(0), Decimal(0)] for i in range(n)]
        for start in range(n - 2):
            for i in range(3):
                for j in range(i + 1):
                    rows[start + i][i - j] += stiff * difference[i] * difference[j]
        half: list[Decimal] = []
        for i, row in enumerate(rows):
            for back in range(min(i, 2), -1, -1):
                j = i - back
                value = row[back]
                for k in range(max(i - 2, 0), j):
                    value -= row[i - k] * rows[j][j - k]
                row[back] = value / rows[j][0] if back else value.sqrt()
            value = w[i] * Decimal(float(y[i]))
            value -= sum(row[b] * half[i - b] for b in range(1, min(i, 2) + 1))
            half.append(value / row[0])
        z = [Decimal(0)] * n
        for i in range(n - 1, -1, -1):
            value = half[i]
            value -= sum(rows[i + b][b] * z[i + b] for b in range(1, min(n - 1 - i, 2) + 1))
            z[i] = value / rows[i][0]
        return np.array([float(v) for v in z])


def _next(spec: Smooth, y: Floats, z: Floats, w: Floats, step: int) -> tuple[Floats, float] | None:
    """The weights after a fit and the measure of change; ``None`` without points below."""
    off = y - z
    below = off[off < 0.0]
    match spec:
        case Asls():
            new = np.where(off > 0.0, spec.p, 1.0 - spec.p)
        case _ if below.size < 2:
            return None
        case Airpls():
            part = np.minimum(off, 0.0) / below.sum()
            new = np.where(off < 0.0, np.exp(min(step, 50) * part), 0.0)
            return new, float(-below.sum() / np.abs(y).sum())
        case Arpls():
            mean, spread = below.mean(), below.std(ddof=1)
            new = 1.0 / (1.0 + np.exp(np.minimum(2.0 * ((off + mean) / spread - 2.0), 700.0)))
    return new, float(np.linalg.norm(new - w) / np.linalg.norm(w))


def _reference(spec: Smooth, y: Floats, digits: int = 60) -> tuple[Floats, int, str]:
    w = np.ones(y.size)
    for fit in range(1, spec.max_iter + 2):
        z = _solve(w, y, spec.lam, digits)
        found = _next(spec, y, z, w, fit)
        if found is None:
            return z, fit, "no_points_below"
        w, change = found
        if change < spec.tol:
            return z, fit, "converged"
    return z, fit, "max_iterations"


@pytest.mark.parametrize("lam", [1e6, 1e13, 1e15, 1e18])
@pytest.mark.parametrize("method", SMOOTH, ids=NAMES)
def test_the_curve_is_right_at_every_stiffness(method: type[Smooth], lam: float) -> None:
    y = _spectrum(1000)
    spec = method(lam=lam)
    values, fits, stop = _reference(spec, y)
    found = baseline(y, spec)
    assert np.abs(found.values - values).max() <= TOLERANCE * np.abs(y).max()
    assert (found.fits, found.stop) == (fits, stop)


@pytest.mark.parametrize("method", SMOOTH, ids=NAMES)
def test_a_line_of_100000_points_is_its_own_baseline(method: type[Smooth]) -> None:
    """The default of 1000 points, times 16 for each doubling, is 1e14 here."""
    line = np.linspace(25.0, 35.0, 100_000)
    found = baseline(line, method(lam=1e6 * 100.0**4))
    np.testing.assert_allclose(found.values, line, rtol=1e-12)


@pytest.mark.parametrize("method", SMOOTH, ids=NAMES)
def test_a_curve_is_right_or_refused(method: type[Smooth]) -> None:
    """From 1e16 up to 1e120 there is an error in place of a wrong curve."""
    y = _spectrum(200)
    refused = []
    for power in range(16, 121):
        spec = method(lam=10.0**power, max_iter=5)
        try:
            found = baseline(y, spec)
        except EngineError as error:
            assert "lam" in str(error)
            refused.append(power)
            continue
        values, *_ = _reference(spec, y, digits=250)
        assert np.abs(found.values - values).max() <= TOLERANCE * np.abs(y).max(), power
    assert refused
    assert refused == list(range(refused[0], 121)), "refused from one stiffness on"
    assert refused[0] > 20, "1e20 is within reach"


@pytest.mark.parametrize(
    "spec",
    [Asls(p=1e-9, max_iter=30), Airpls(tol=1e-12, max_iter=30)],
    ids=lambda spec: spec.method,
)
def test_few_points_that_lie_close_together_lower_the_limit(spec: Smooth) -> None:
    """A stiff curve below a parabola touches it at a few neighbours, and the rest counts little."""
    y = np.linspace(-1.0, 1.0, 200) ** 2
    refused = []
    for power in range(8, 31):
        stiff = spec.model_copy(update={"lam": 10.0**power})
        try:
            found = baseline(y, stiff)
        except EngineError:
            refused.append(power)
            continue
        values, *_ = _reference(stiff, y, digits=120)
        assert np.abs(found.values - values).max() <= TOLERANCE, power
    assert refused
    assert 10 < refused[0] < 20


@pytest.mark.parametrize("power", [-1040, -900, -530, 515, 900, 1010])
@pytest.mark.parametrize(
    "spec",
    [
        Asls(),
        Airpls(),
        Arpls(),
        Modpoly(),
        Snip(half_window=30),
        RollingBall(half_window=30),
        Morphological(half_window=30),
    ],
    ids=lambda spec: spec.method,
)
def test_the_size_of_the_data_changes_nothing(spec: BaselineSpec, power: int) -> None:
    """Data times a power of two have the baseline times that power, though squares overflow."""
    y = np.round(_spectrum(400), 6)
    plain = baseline(y, spec)
    scaled = baseline(np.ldexp(y, power), spec)
    assert (scaled.fits, scaled.stop) == (plain.fits, plain.stop)
    # Below 2**-1022 a number has fewer digits.
    spacing = np.ldexp(1.0, -1074 - power) if power < -1000 else 0.0
    allowed = 1e-12 * np.abs(y).max() + 100.0 * spacing
    assert np.abs(np.ldexp(scaled.values, -power) - plain.values).max() <= allowed


@pytest.mark.parametrize(
    ("offset", "airpls", "modpoly"),
    [(0.0, 2.7, 2.4), (50.0, 1.3, 1.3), (1000.0, 0.0, 0.4)],
)
def test_the_distance_from_the_middle_of_the_noise(
    offset: float,
    airpls: float,
    modpoly: float,
) -> None:
    """The table of the documentation: two of the methods depend on the constant below the noise."""
    noise = np.random.default_rng(8).normal(size=(40, 1000))
    expected = {Arpls(): 0.1, Asls(): 1.7, Airpls(): airpls, Modpoly(): modpoly}
    for spec, distance in expected.items():
        values = [baseline(offset + row, spec).values.mean() for row in noise]
        assert offset - np.mean(values) == pytest.approx(distance, abs=0.1), spec.method
