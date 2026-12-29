r"""A budget stop at a stationary point keeps the standard errors of derived quantities.

A fit that spends its evaluation budget reports ``success=False``, although its end
point can already be stationary: no convergence test fired before the budget ran
out. The parameters keep their standard errors there, so height, area and FWHM
keep theirs too, unless the checks a converged fit passes refuse the end point or the
solver is ``irls``. Every other failed fit reports ``"fit_failed"``.

**Reference.** The delta method over the returned covariance, written out here with
the closed forms of a Gaussian: $\text{FWHM} = 2\sqrt{2 \ln 2}\,\sigma$,
$\text{area} = A \sigma \sqrt{2\pi}$, height $= A$. It shares no code with the engine.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from spectrafit_core import FitOptions, FitResult, MeasurementData, compose, fit, gaussian

X = np.linspace(-5.0, 5.0, 101)
Y = 2.0 * np.exp(-0.5 * X**2) + np.random.default_rng(0).normal(0.0, 0.02, X.size)
QUANTITIES = ("g.height", "g.area", "g.fwhm")


def _fit(
    start: tuple[float, float, float],
    y: np.ndarray = Y,
    **options: object,
) -> FitResult:
    amplitude, center, sigma = start
    graph = compose([gaussian("g", amplitude=amplitude, center=center, sigma=sigma)]).build()
    return fit(graph, MeasurementData(x=X.tolist(), y=y.tolist()), FitOptions(**options))


def _optimum() -> tuple[float, float, float]:
    p = _fit((1.0, 0.5, 1.5)).parameters
    return p["g.amplitude"].value, p["g.center"].value, p["g.sigma"].value


def _near_optimum(**options: object) -> FitResult:
    """The smallest budget, from 0.1 % off the optimum, with a tolerance it cannot meet."""
    a, c, s = _optimum()
    start = (a * 1.001, c + 1e-3, s * 1.001)
    return _fit(start, max_iterations=1, tolerance=1e-15, **options)


def _delta_method(result: FitResult) -> dict[str, float]:
    order = result.covariance_param_order
    cov = np.asarray(result.covariance, dtype=float)
    a = result.parameters["g.amplitude"].value
    s = result.parameters["g.sigma"].value
    root = math.sqrt(2.0 * math.pi)
    gradients = {
        "g.height": {"g.amplitude": 1.0},
        "g.area": {"g.amplitude": s * root, "g.sigma": a * root},
        "g.fwhm": {"g.sigma": 2.0 * math.sqrt(2.0 * math.log(2.0))},
    }
    out = {}
    for name, gradient in gradients.items():
        g = np.array([gradient.get(key, 0.0) for key in order])
        out[name] = math.sqrt(float(g @ cov @ g))
    return out


def _assert_withheld(result: FitResult) -> None:
    for name in QUANTITIES:
        assert result.derived[name].stderr is None, name
        assert result.derived[name].stderr_reason == "fit_failed", name


@pytest.mark.parametrize("solver", ["lm", "trf", "geodesic"])
def test_a_stationary_budget_stop_reports_derived_stderr(solver: str) -> None:
    """The stop stays a failure; the standard errors are those of the covariance."""
    result = _near_optimum(solver=solver)
    assert result.termination == "budget_exhausted"
    assert result.stationarity is not None
    assert result.stationarity.stationary
    assert not result.success

    expected = _delta_method(result)
    for name in QUANTITIES:
        derived = result.derived[name]
        assert derived.stderr_reason is None, name
        assert derived.stderr == pytest.approx(expected[name], rel=1e-9), name


def test_a_budget_stop_before_the_optimum_stays_withheld() -> None:
    """The same stop away from the optimum is not stationary: no standard error."""
    result = _fit((1.0, 0.5, 1.5), max_iterations=1)
    assert result.termination == "budget_exhausted"
    assert result.stationarity is not None
    assert not result.stationarity.stationary
    _assert_withheld(result)


def test_a_runaway_at_a_budget_stop_stays_withheld() -> None:
    r"""A peak far wider than the data is stationary and has a covariance, but is no fit.

    A positive peak started at amplitude $10^{-9}$ on a dip becomes a constant: its
    width ends near $7 \times 10^9$ on an axis of length 10. A converged fit that ends
    like this is refused by the off-domain guard, so a budget stop must be too.
    """
    result = _fit((1e-9, 0.0, 1.0), y=5.0 - np.exp(-0.5 * X**2), max_iterations=1, tolerance=1e-15)
    assert result.termination == "budget_exhausted"
    assert result.stationarity is not None
    assert result.stationarity.stationary
    assert result.covariance is not None
    assert result.parameters["g.sigma"].value > 1e6
    _assert_withheld(result)


def test_a_masked_point_does_not_widen_the_range_of_the_guard() -> None:
    """With the masked abscissa in its range the guard would let the runaway width through."""
    graph = compose([gaussian("g", amplitude=1e-9, center=0.0, sigma=1.0)]).build()
    y = 5.0 - np.exp(-0.5 * X**2)
    data = MeasurementData(
        x=[*X.tolist(), 1e11],
        y=[*y.tolist(), 0.0],
        mask=[False] * X.size + [True],
    )
    result = fit(graph, data, FitOptions(max_iterations=1, tolerance=1e-15))
    assert result.termination == "budget_exhausted"
    assert result.stationarity is not None
    assert result.stationarity.stationary
    assert 1e6 < result.parameters["g.sigma"].value < 1e11
    _assert_withheld(result)


def test_an_unresolved_line_at_a_budget_stop_stays_withheld() -> None:
    """A line seen by one sample only is stationary, but is no fit."""
    y = np.where(np.abs(X) < 1e-9, 2.0, 0.0)
    result = _fit((2.0, 0.0, 0.01), y=y, max_iterations=1, tolerance=1e-15)
    assert result.termination == "budget_exhausted"
    assert result.stationarity is not None
    assert result.stationarity.stationary
    assert result.covariance is not None
    _assert_withheld(result)


def test_an_irls_budget_stop_stays_withheld() -> None:
    """Its weights may still be moving, and its covariance with them."""
    result = _near_optimum(solver="irls:bisquare")
    assert result.termination == "budget_exhausted"
    assert result.stationarity is not None
    assert result.stationarity.stationary
    assert not result.success
    _assert_withheld(result)
