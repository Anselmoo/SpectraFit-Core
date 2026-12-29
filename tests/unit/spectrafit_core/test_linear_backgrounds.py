"""The backgrounds that are linear in every coefficient: ``chebyshev``, ``bspline``, ``poly2d``."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.polynomial import Chebyshev, polynomial
from numpy.polynomial import chebyshev as cheb
from scipy.interpolate import BSpline
from spectrafit_core import (
    FitGraph,
    FitOptions,
    MeasurementData,
    ModelNodeSpec,
    SpecError,
    evaluate,
    fit,
)
from spectrafit_core.compose import bspline, chebyshev, gaussian, poly2d

X = np.linspace(7100.0, 7250.0, 301)
KNOTS = np.linspace(7100.0, 7250.0, 12)
ORDERS = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3)]
C = np.array([1.0, -0.7, 0.9, 0.6, -0.5, 0.8, 0.4, -0.6, 0.3, 1.1, -0.9, 0.2, 0.5, 0.7])


def _curve(node: ModelNodeSpec) -> np.ndarray:
    values = {f"{node.id}.{name}": p.value for name, p in node.parameters.items()}
    return evaluate(FitGraph(nodes=[node]), values, MeasurementData(x=X, y=0.0 * X))


def test_the_curves_are_those_of_numpy_and_scipy() -> None:
    named = {f"c{k}": c for k, c in enumerate(C)}
    node = chebyshev("bg", order=13, x_min=7100.0, x_max=7250.0, **named)
    np.testing.assert_allclose(_curve(node), Chebyshev(C, domain=[7100.0, 7250.0])(X), atol=1e-12)
    # 12 knots make 14 coefficients.
    clamped = np.r_[[KNOTS[0]] * 3, KNOTS, [KNOTS[-1]] * 3]
    expected = BSpline(clamped, C, 3)(X)
    np.testing.assert_allclose(_curve(bspline("bg", knots=KNOTS, **named)), expected, atol=1e-12)
    ones = {f"c{i}": 1.0 for i in range(14)}
    np.testing.assert_allclose(_curve(bspline("bg", knots=KNOTS, **ones)), 1.0, atol=1e-14)


def _surface(c: np.ndarray, x: np.ndarray, y: np.ndarray) -> ModelNodeSpec:
    named = {f"c_{i}_{j}": c[i, j] for i, j in ORDERS}
    sides = {"x_min": x.min(), "x_max": x.max(), "y_min": y.min(), "y_max": y.max()}
    return poly2d("bg", **named, **sides)


def test_poly2d_is_the_cubic_surface_in_powers() -> None:
    """The coefficients of the powers become those of the kernel as on the page of the models."""
    k = [1.3, -0.7, 0.4, 2.1, -1.6, 0.9, 0.35, -1.2, 0.8, -0.45]
    c = np.zeros((4, 4))
    c[0, 0] = k[0] + (k[3] + k[5]) / 2
    c[1, 0] = k[1] + 3 * k[6] / 4 + k[8] / 2
    c[0, 1] = k[2] + 3 * k[9] / 4 + k[7] / 2
    c[2, 0], c[1, 1], c[0, 2] = k[3] / 2, k[4], k[5] / 2
    c[3, 0], c[2, 1], c[1, 2], c[0, 3] = k[6] / 4, k[7] / 2, k[8] / 2, k[9] / 4
    x, y = (axis.ravel() for axis in np.meshgrid(*[np.linspace(-1.0, 1.0, 41)] * 2))
    powers = np.zeros((4, 4))
    for (i, j), value in zip(ORDERS, k, strict=True):
        powers[i, j] = value
    expected = polynomial.polyval2d(x, y, powers)
    # The fit of exact data from 0 ends at the coefficients and at the surface.
    data = MeasurementData(x=np.column_stack([x, y]), y=expected)
    result = fit(FitGraph(nodes=[_surface(0.0 * c, x, y)]), data)
    assert np.abs(np.array(result.best_fit) - expected).max() <= 1e-12 * np.abs(expected).max()
    for i, j in ORDERS:
        found = result.parameters[f"bg.c_{i}_{j}"].value
        assert found == pytest.approx(c[i, j], abs=1e-12)


def test_a_surface_under_a_map_is_fitted() -> None:
    x, y = (axis.ravel() for axis in np.meshgrid(np.linspace(7100.0, 7150.0, 30), KNOTS))
    c = np.array([[2.0, 0.5, -0.8, 0.3], [0.4, -0.6, 0.7, 0], [0.9, -0.3, 0, 0], [0.2, 0, 0, 0]])
    u, v = ((a - a.min()) / np.ptp(a) * 2 - 1 for a in (x, y))
    noise = np.random.default_rng(1).normal(scale=1e-3, size=len(x))
    data = MeasurementData(x=np.column_stack([x, y]), y=cheb.chebval2d(u, v, c) + noise)
    result = fit(FitGraph(nodes=[_surface(0.0 * c, x, y)]), data)
    assert result.success
    for i, j in ORDERS:
        found = result.parameters[f"bg.c_{i}_{j}"]
        assert abs(found.value - c[i, j]) < 4.0 * found.stderr


def test_varpro_equals_lm_with_a_chebyshev_background() -> None:
    peak = 5.0 * np.exp(-0.5 * ((X - 7170.0) / 6.0) ** 2)
    noise = np.random.default_rng(5).normal(scale=0.01, size=len(X))
    data = MeasurementData(x=X, y=peak + Chebyshev(C[:8], domain=[7100.0, 7250.0])(X) + noise)
    line = gaussian("g", amplitude=3.0, center=7168.0, sigma=8.0)
    graph = FitGraph(nodes=[line, chebyshev("bg", order=7, x_min=7100.0, x_max=7250.0)])
    lm, varpro = (fit(graph, data, FitOptions(solver=s)) for s in ("lm", "varpro"))
    assert lm.success
    assert varpro.success
    for name, parameter in lm.parameters.items():
        assert varpro.parameters[name].value == pytest.approx(parameter.value, rel=1e-9, abs=0.0)
    for k, c in enumerate(C[:8]):
        found = lm.parameters[f"bg.c{k}"]
        assert abs(found.value - c) < 5.0 * found.stderr
    assert not lm.parameters["bg.x_min"].vary


def test_a_factory_refuses_constants_out_of_order_and_unknown_coefficients() -> None:
    with pytest.raises(ValueError, match=r"must increase, got 2.0 before 2.0"):
        chebyshev("bg", order=1, x_min=2.0, x_max=2.0)
    with pytest.raises(ValueError, match="must not be negative"):
        chebyshev("bg", order=-1, x_min=0.0, x_max=2.0)
    with pytest.raises(TypeError, match="unexpected keyword 'c2'"):
        chebyshev("bg", order=1, x_min=0.0, x_max=2.0, c2=1.0)
    with pytest.raises(ValueError, match=r"must increase, got 3.0 before 1.0"):
        bspline("bg", knots=[0.0, 3.0, 1.0])
    with pytest.raises(ValueError, match="two knots or more"):
        bspline("bg", knots=[0.0])
    # The knots are given as such, not as parameters.
    with pytest.raises(TypeError, match="unexpected keyword 't0'"):
        bspline("bg", knots=[0.0, 1.0], t0=1.0)


def test_the_engine_refuses_constants_out_of_order_and_free_ones() -> None:
    node = bspline("bg", knots=[7100.0, 7170.0, 7250.0])
    node.parameters["t1"].value = 7100.0
    with pytest.raises(SpecError, match="node 'bg': the knots must increase: t0 = 7100") as caught:
        fit(FitGraph(nodes=[node]), MeasurementData(x=X, y=X))
    assert (caught.value.kind, caught.value.node) == ("invalid_option", "bg")
    node = chebyshev("bg", order=1, x_min=7100.0, x_max=7250.0)
    node.parameters["x_max"].vary = True
    with pytest.raises(SpecError, match=r"'bg.x_max' is a constant of the model 'chebyshev'"):
        fit(FitGraph(nodes=[node]), MeasurementData(x=X, y=X))
