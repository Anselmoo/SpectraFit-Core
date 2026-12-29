"""The seven baselines against pybaselines 1.2.1 on 50 spectra.

A repeated fit is compared with the same settings and the same rule for its end, to a relative 1e-6 and
an absolute 1e-9 of the largest value. That is far above rounding: ``baselines_self_variation.json``
records how far pybaselines itself moves with the last bit of its input. The methods with
windows agree to 1e-12 of the largest value of the spectrum.

Largest differences: 2.4 % of the tolerance for asls, 1.2 % for airpls, 0.02 % for arpls
and 4e-8 for modpoly; 5.7e-16 of the largest value for snip, 1.0e-14 for rolling_ball and 0 for
morphological.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pybaselines
import pytest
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

from tests.oracles.baseline_cases import (
    ATOL_OF_LARGEST,
    HALF_WINDOW,
    ORACLE_SETTINGS,
    POINTS,
    SEEDS,
    Floats,
    load_record,
    oracle,
    spectrum,
)

REPEATED: dict[str, BaselineSpec] = {
    "asls": Asls(lam=1e6, p=0.01, max_iter=50, tol=1e-3),
    "airpls": Airpls(lam=1e6, max_iter=50, tol=1e-3),
    "arpls": Arpls(lam=1e5, max_iter=50, tol=1e-3),
    "modpoly": Modpoly(degree=3, max_iter=250, tol=1e-3),
}
WINDOWED: dict[str, tuple[BaselineSpec, str, dict[str, int]]] = {
    "snip": (Snip(half_window=HALF_WINDOW), "snip", {"max_half_window": HALF_WINDOW}),
    "rolling_ball": (
        RollingBall(half_window=HALF_WINDOW),
        "rolling_ball",
        {"half_window": HALF_WINDOW},
    ),
    "morphological": (
        Morphological(half_window=HALF_WINDOW),
        "mor",
        {"half_window": HALF_WINDOW},
    ),
}
WINDOW_TOLERANCE = 1e-12


def _native(x: Floats, y: Floats, spec: BaselineSpec) -> Floats:
    return baseline(y, spec, x=x if isinstance(spec, Modpoly) else None).values


def _excess(found: Floats, expected: Floats) -> float:
    """The largest difference in units of what is allowed for a repeated fit."""
    size = np.abs(expected)
    allowed = load_record().rtol * size + ATOL_OF_LARGEST * size.max()
    return float((np.abs(found - expected) / allowed).max())


def test_the_tolerance_has_a_recorded_basis() -> None:
    """The record is of this program and these spectra, and lies well below the tolerance."""
    record = load_record()
    assert record.pybaselines == pybaselines.__version__ == "1.2.1"
    assert (record.seeds, record.points) == (len(SEEDS), POINTS)
    assert record.rtol == 1e-6
    assert record.atol_of_largest == ATOL_OF_LARGEST
    assert set(record.variation) == set(REPEATED)
    for method, variation in record.variation.items():
        assert 0.0 < variation.relative < record.rtol / 10.0, method


@pytest.mark.parametrize("method", list(REPEATED))
def test_a_repeated_fit_equals_pybaselines(method: str) -> None:
    excess = []
    for seed in SEEDS:
        x, y = spectrum(seed)
        expected = oracle(x, y, method, **ORACLE_SETTINGS[method])
        excess.append(_excess(_native(x, y, REPEATED[method]), expected))
    assert max(excess) <= 1.0, (int(np.argmax(excess)), max(excess))


@pytest.mark.parametrize("method", list(WINDOWED))
def test_a_method_with_windows_equals_pybaselines(method: str) -> None:
    spec, name, settings = WINDOWED[method]
    worst = 0.0
    for seed in SEEDS:
        x, y = spectrum(seed)
        off = np.abs(_native(x, y, spec) - oracle(x, y, name, **settings)).max()
        worst = max(worst, float(off / np.abs(y).max()))
    assert worst <= WINDOW_TOLERANCE


def _upper_modpoly(x: Floats, y: Floats) -> Floats:
    """A polynomial above the data: the maximum in place of the minimum."""
    basis = np.linalg.qr(np.vander(x / 500.0 - 1.0, 4))[0]
    cut, fit = y, basis @ (basis.T @ y)
    for _ in range(250):
        cut = np.maximum(cut, fit)
        last, fit = fit, basis @ (basis.T @ cut)
        if np.linalg.norm(fit - last) < 1e-3 * np.linalg.norm(last):
            break
    return fit


def _first_order(method: str) -> Callable[[Floats, Floats], Floats]:
    """The same method with a penalty on first differences."""
    return lambda x, y: oracle(x, y, method, **ORACLE_SETTINGS[method], diff_order=1)


WRONG: dict[str, tuple[str, Callable[[Floats, Floats], Floats]]] = {
    "asls, p and 1 - p swapped": ("asls", lambda x, y: _native(x, y, Asls(lam=1e6, p=0.99))),
    "asls, first differences": ("asls", _first_order("asls")),
    "airpls, first differences": ("airpls", _first_order("airpls")),
    "arpls, first differences": ("arpls", _first_order("arpls")),
    "modpoly, maximum": ("modpoly", _upper_modpoly),
}


@pytest.mark.parametrize("name", list(WRONG))
def test_the_comparison_tells_a_wrong_method(name: str) -> None:
    """On each of the 50 spectra a wrong method is off by far more than is allowed."""
    method, wrong = WRONG[name]
    for seed in SEEDS:
        x, y = spectrum(seed)
        expected = oracle(x, y, method, **ORACLE_SETTINGS[method])
        assert _excess(wrong(x, y), expected) > 100.0, seed


def test_the_comparison_tells_a_clipping_that_stops_early() -> None:
    spec = Snip(half_window=HALF_WINDOW - 1)
    for seed in SEEDS:
        x, y = spectrum(seed)
        expected = oracle(x, y, "snip", max_half_window=HALF_WINDOW)
        off = np.abs(_native(x, y, spec) - expected).max()
        assert off > 100.0 * WINDOW_TOLERANCE * np.abs(y).max(), seed
