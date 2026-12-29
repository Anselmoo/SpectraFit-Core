"""The search box of ``solver="global"`` does not bound its LM refinements.

The differential-evolution search samples a parameter the request leaves unbounded
inside a data-aware box (a centre inside the observed x-range, a width up to the
x-span). That box does not hold the refinements: they can leave it within the
request's own bounds, so a minimum outside the box is reached.

A finite request bound always wins over the data: a one-sided bound beyond the
data-aware range (a centre ``min`` above the largest x, a width ``max`` below the
smallest width edge) moves the box onto the request instead of inverting it.

Oracle: ``scipy.optimize.least_squares`` (Levenberg-Marquardt, unbounded, analytic
Jacobian, ``ftol = xtol = gtol = 1e-15``) started at the truth, on the same data.
"""

from __future__ import annotations

import json
from collections.abc import Callable

import numpy as np
import pytest
from scipy.optimize import least_squares
from spectrafit_core import FitGraph, FitOptions, MeasurementData, _core, fit
from spectrafit_core.compose import compose, gaussian

_X = np.linspace(-5.0, 5.0, 101)


def _gauss(x: np.ndarray, a: float, c: float, s: float) -> np.ndarray:
    return a * np.exp(-0.5 * ((x - c) / s) ** 2)


def _oracle(y: np.ndarray, start: list[float]) -> np.ndarray:
    def residual(p: np.ndarray) -> np.ndarray:
        return _gauss(_X, *p) - y

    def jacobian(p: np.ndarray) -> np.ndarray:
        a, c, s = p
        e = np.exp(-0.5 * ((_X - c) / s) ** 2)
        return np.column_stack([e, a * e * (_X - c) / s**2, a * e * (_X - c) ** 2 / s**3])

    tol = 1e-15
    fit_ = least_squares(residual, start, jac=jacobian, method="lm", ftol=tol, xtol=tol, gtol=tol)
    return fit_.x


def _data(center: float, sigma: float) -> np.ndarray:
    return _gauss(_X, 3.0, center, sigma) + 1e-3 * np.sin(1.7 * np.arange(_X.size))


def _graph() -> FitGraph:
    # Amplitude and centre unbounded, width bounded below only.
    return compose([gaussian("p", amplitude=1.0, center=0.0, sigma=1.0, sigma_min=1e-6)]).build()


@pytest.mark.parametrize(
    ("center", "sigma"),
    [
        (7.0, 2.0),  # centre beyond the upper data edge, its flank in the data
        (-7.0, 2.0),  # centre beyond the lower data edge
        (0.0, 14.0),  # width beyond the data span
    ],
)
def test_global_reaches_a_minimum_outside_its_search_box(center: float, sigma: float) -> None:
    y = _data(center, sigma)
    result = fit(
        _graph(),
        MeasurementData(x=_X.tolist(), y=y.tolist()),
        FitOptions(solver="global", seed=42),
    )
    oracle = _oracle(y, [3.0, center, sigma])
    got = [result.parameters[f"p.{k}"].value for k in ("amplitude", "center", "sigma")]
    assert result.success, result.message
    assert result.stationarity is not None
    assert result.stationarity.stationary
    assert all(p.at_bound is None for p in result.parameters.values())
    np.testing.assert_allclose(got, oracle, rtol=1e-5)
    # The end point lies outside the search box: centre in [-5, 5], width up to 10.
    assert abs(got[1]) > 5.0 or got[2] > 10.0


@pytest.mark.parametrize(
    ("truth", "bound"),
    [
        (7.0, {"center_min": 6.0}),  # min above the largest x
        (-7.0, {"center_max": -6.0}),  # max below the smallest x
    ],
)
def test_global_searches_a_centre_bounded_beyond_the_data(
    truth: float,
    bound: dict[str, float],
) -> None:
    """A one-sided centre bound beyond the data is searched, not a panic.

    The request interval of the centre lies entirely outside the x-range, so
    the data-aware edge of the open side would invert the search box. The
    request bound wins: the box starts at the bound and spans the x-range's
    width on the open side, and the fit reaches the oracle's minimum there.
    """
    y = _data(truth, 2.0)
    start = next(iter(bound.values()))
    graph = compose(
        [gaussian("p", amplitude=1.0, center=start, sigma=1.0, sigma_min=1e-6, **bound)],
    ).build()
    result = fit(
        graph,
        MeasurementData(x=_X.tolist(), y=y.tolist()),
        FitOptions(solver="global", seed=42),
    )
    oracle = _oracle(y, [3.0, truth, 2.0])
    got = [result.parameters[f"p.{k}"].value for k in ("amplitude", "center", "sigma")]
    assert result.success, result.message
    assert all(p.at_bound is None for p in result.parameters.values())
    np.testing.assert_allclose(got, oracle, rtol=1e-5)
    centre = result.parameters["p.center"]
    assert (centre.min, centre.max) == (
        bound.get("center_min", -np.inf),
        bound.get("center_max", np.inf),
    )


def test_global_with_a_width_max_below_the_data_aware_edge_gives_a_result() -> None:
    """A width ``max`` below the search box's lower width edge gives a result.

    The data-aware lower edge of a width is 1e-6; a request ``max`` of 1e-7
    would invert the box. The fit returns a finite, typed result whose width
    respects the request.
    """
    graph = compose(
        [gaussian("p", amplitude=1.0, center=0.0, sigma=1e-7, sigma_max=1e-7)],
    ).build()
    y = _data(0.0, 1.0)
    result = fit(
        graph,
        MeasurementData(x=_X.tolist(), y=y.tolist()),
        FitOptions(solver="global", seed=42),
    )
    assert np.isfinite(result.chi2)
    assert result.parameters["p.sigma"].value <= 1e-7
    assert result.parameters["p.sigma"].max == 1e-7


@pytest.mark.parametrize(
    ("bounds", "inside"),
    [
        ({"min": 100.0, "max": None}, lambda v: v >= 100.0),
        ({"min": None, "max": -5.0}, lambda v: v <= -5.0),
    ],
)
def test_global_with_an_amplitude_bound_beyond_the_data_aware_range_gives_a_result(
    bounds: dict[str, float | None],
    inside: Callable[[float], bool],
) -> None:
    """An amplitude bound beyond the data-aware amplitude range gives a result.

    The data-aware amplitude range here is about [0, 12] (four times the
    largest ``|y|``). The engine's JSON entry point accepts a start outside the bounds
    and projects it, so a ``min`` of 100 or a ``max`` of -5 with a start of 1
    would invert the search box. The fit returns a finite result inside the
    request bounds.
    """
    params = {
        "amplitude": {"value": 1.0, "vary": True, **bounds},
        "center": {"value": 0.0, "min": None, "max": None, "vary": True},
        "sigma": {"value": 1.0, "min": 1e-6, "max": None, "vary": True},
    }
    graph = {
        "schema_version": "0.1",
        "expr_edges": [],
        "nodes": [{"id": "p", "model_type": "gaussian", "parameters": params}],
    }
    y = _data(0.0, 1.0)
    options = json.dumps(
        {"solver": "global", "max_iterations": 200, "tolerance": 1e-10, "seed": 42},
    )
    raw = _core.fit_arrays(json.dumps(graph), _X, y, None, [_X.size], 1, options)
    result = json.loads(raw)
    assert np.isfinite(result["chi2"])
    assert inside(result["parameters"]["p.amplitude"]["value"])
