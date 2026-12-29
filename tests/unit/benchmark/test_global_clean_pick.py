"""The global solver does not prefer a degenerate converged refinement.

``solver="global"`` refines the best candidates of the differential-evolution search
with LM. It prefers the clean refinement with the lowest objective: converged
(``success``, which requires a stationary end point) and without a bound,
identifiability or ill-conditioning warning. Only when no refinement is clean does it
return the lowest objective overall.

OF-008 (two Gaussians on x in [-5, 5], widths bounded below only) has a clean
minimum, chi2 about 79.454, with the second peak centred just outside the data, at
x = -5.12. The search box (centres in the x-range, widths up to the x-span) does not
hold the refinements: they can leave it within the request's bounds and reach it.

At seed 42 (the benchmark's seed) the best candidates lie elsewhere. One converged refinement is
degenerate: the first peak's width sits on its lower bound with its centre at the
data edge, and the fit warns about both. It is not clean. The others widen the first
peak without limit: the objective keeps falling towards that of a constant offset
(chi2 about 90.0821 as the width goes to infinity), so that basin has no finite
minimum. The fit returns the lowest of them, beyond the search box's width edge, and
reports it as what it is: no success, not stationary.
"""

from __future__ import annotations

import numpy as np
from oracles.backends import get_backends
from oracles.cases import build_catalog
from scipy.optimize import least_squares
from spectrafit_core import FitResult, fit

OF008_CHI2_AT_SEARCH_EDGE = 93.9576794138688
"""chi2 of the best seed-42 refinement held at width 10, the search box's edge."""

OF008_CHI2_INFIMUM = 90.0821117
"""chi2 of the constant-offset limit (first width fixed at 1e6, measured), rounded down."""

OF008_CHI2_MINIMUM = 79.45408469002588
"""chi2 of the clean minimum with the second peak outside the data: the core at seed 0
and the default tolerance. scipy ``least_squares`` (lm, 1e-15) from that point gives
79.45408463377049, 7.1e-10 lower."""

_KEYS = ("p0.amplitude", "p0.center", "p0.sigma", "p1.amplitude", "p1.center", "p1.sigma")


def _of008(seed: int | None) -> tuple[FitResult, np.ndarray, np.ndarray]:
    case = next(c for c in build_catalog() if c.id == "OF-008")
    assert case.solver_hint == "global"
    backend = next(b for b in get_backends() if b.name == "spectrafit")
    graph, data, options = backend.build(case)
    result = fit(graph, data, options.model_copy(update={"seed": seed}))
    return result, np.asarray(data.x, dtype=float).ravel(), np.asarray(data.y, dtype=float)


def test_of008_does_not_prefer_a_degenerate_converged_refinement() -> None:
    result, _x, _y = _of008(42)
    assert result.success is False
    assert result.stationarity is not None
    assert result.stationarity.stationary is False
    # The returned end point is not the degenerate one, and the search box does not
    # hold it: the width runs past the box edge, and the objective falls below the
    # value at that edge, towards the constant-offset limit.
    assert result.parameters["p0.sigma"].at_bound is None
    assert result.parameters["p0.sigma"].value > 10.0
    assert OF008_CHI2_INFIMUM < result.chi2 < OF008_CHI2_AT_SEARCH_EDGE


def test_of008_reaches_its_clean_minimum_outside_the_search_box() -> None:
    result, x, y = _of008(0)
    assert result.success, result.message
    assert result.stationarity is not None
    assert result.stationarity.stationary
    assert result.warnings == []
    assert all(result.parameters[k].at_bound is None for k in _KEYS)
    assert np.isclose(result.chi2, OF008_CHI2_MINIMUM, rtol=1e-6), result.chi2
    got = np.array([result.parameters[k].value for k in _KEYS])
    assert got[4] < -5.0  # the second centre lies outside the data
    # Oracle: scipy's unbounded LM from that point stays there.

    def residual(p: np.ndarray) -> np.ndarray:
        g = lambda a, c, s: a * np.exp(-0.5 * ((x - c) / s) ** 2)
        return g(*p[:3]) + g(*p[3:]) - y

    oracle = least_squares(residual, got, method="lm", ftol=1e-15, xtol=1e-15, gtol=1e-15)
    assert np.isclose(2.0 * oracle.cost, result.chi2, rtol=1e-8)
    # The peak outside the data sits in a flat valley: compare in units of the
    # standard error (the default tolerance stops within 2.6e-4 of it).
    stderr = np.array([result.parameters[k].stderr for k in _KEYS], dtype=float)
    assert np.all(np.abs(got - oracle.x) <= 1e-3 * stderr), (got - oracle.x) / stderr
