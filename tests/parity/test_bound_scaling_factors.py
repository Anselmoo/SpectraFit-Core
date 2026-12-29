r"""The scaling of ``"trf"`` near bounds against its written formula, and a fit that needs it.

For a parameter $\theta$ with bounds $[l, u]$ and the gradient component $g$, the factor is the
part of the box left in the direction of descent,

$$v = \frac{\theta - l}{u - l} \;\; (g > 0), \qquad v = \frac{u - \theta}{u - l} \;\; (g < 0),$$

and 1 with fewer than two finite bounds. The damping uses $D / \sqrt{v}$ in place of $D$, so the
first step of a fit solves $(J^\top J + \lambda D^2 / v)\,\delta = -J^\top r$ with
$\lambda = 10^{-3}$. The steps below stay far from the bounds, and the bounds themselves then
have no other effect on them.
"""

from __future__ import annotations

import numpy as np
import pytest
from spectrafit_core import (
    Budget,
    FitGraph,
    FitOptions,
    FitResult,
    MeasurementData,
    ModelNodeSpec,
    ModelType,
    Parameter,
    fit,
)

scipy_optimize = pytest.importorskip("scipy.optimize")

LAMBDA = 1e-3
KEYS = ("g.amplitude", "g.center", "g.sigma", "k.c")
X = np.linspace(-6.0, 6.0, 121)
INF = float("inf")


def _model(theta: np.ndarray) -> np.ndarray:
    """Gaussian of peak height plus a constant at ``X``.

    Returns:
        The curve.
    """
    a, c, s, k = theta
    return a * np.exp(-0.5 * ((X - c) / s) ** 2) + k


def _jacobian(theta: np.ndarray) -> np.ndarray:
    """Derivatives of :func:`_model`, one column per parameter.

    Returns:
        The Jacobian.
    """
    a, c, s, _ = theta
    z = (X - c) / s
    shape = np.exp(-0.5 * z**2)
    return np.column_stack([shape, a * shape * z / s, a * shape * z**2 / s, np.ones_like(X)])


def _fit(
    solver: str,
    start: np.ndarray,
    box: list[tuple[float, float]],
    y: np.ndarray,
    *,
    scale: float | None = None,
    budget: Budget | None = None,
    tolerance: float = 1e-12,
) -> FitResult:
    """Fit :func:`_model` to ``y``; ``scale`` is that of the amplitude.

    Returns:
        The result.
    """
    given = {
        key: Parameter(value=float(v), min=lo, max=hi, scale=scale if key == KEYS[0] else None)
        for key, v, (lo, hi) in zip(KEYS, start, box, strict=True)
    }
    graph = FitGraph(
        nodes=[
            ModelNodeSpec(
                id=node,
                model_type=kind,
                parameters={k.split(".")[1]: p for k, p in given.items() if k.startswith(node)},
            )
            for node, kind in (("g", ModelType.GAUSSIAN), ("k", ModelType.CONSTANT))
        ],
    )
    options = FitOptions(solver=solver, budget=budget, tolerance=tolerance)
    return fit(graph, MeasurementData(x=X, y=y), options)


def _fit_height(solver: str, y: np.ndarray, scale: float) -> FitResult:
    """Fit the height of a Gaussian, from 1 in a box from 0 to 10, to ``y``.

    Returns:
        The result.
    """
    peak = {
        "amplitude": Parameter(value=1.0, min=0.0, max=10.0, scale=scale),
        "center": Parameter(value=0.0, vary=False),
        "sigma": Parameter(value=1.0, vary=False),
    }
    return fit(
        FitGraph(nodes=[ModelNodeSpec(id="g", model_type=ModelType.GAUSSIAN, parameters=peak)]),
        MeasurementData(x=X, y=y),
        FitOptions(solver=solver, tolerance=1e-8),
    )


def _values(result: FitResult) -> np.ndarray:
    return np.array([result.parameters[key].value for key in KEYS])


START = np.array([2.5, 0.0, 1.0, 0.5])
#: Descent raises the amplitude and lowers the constant (see the assertions in the test).
Y = _model(np.array([2.9, 0.2, 1.1, 0.35]))
BOXES = {
    "two-sided": [(0.0, 5.0), (-4.0, 1.0), (0.5, 5.5), (-1.5, 6.5)],
    "one-sided": [(0.0, INF), (-INF, 1.0), (0.1, INF), (-INF, INF)],
    "mixed": [(2.0, 4.5), (-INF, 1.0), (0.1, 1.9), (-1.5, INF)],
}


def _first_step(box: list[tuple[float, float]], *, scaled: bool) -> np.ndarray:
    """The first step from the formula, with or without the factors.

    Returns:
        The step.
    """
    jac = _jacobian(START)
    r = _model(START) - Y
    g = jac.T @ r
    assert g[0] < 0.0 < g[3]
    left = [
        (hi - v if gi < 0.0 else v - lo) / (hi - lo) if np.isfinite(hi - lo) else 1.0
        for v, gi, (lo, hi) in zip(START, g, box, strict=True)
    ]
    v = np.array(left) if scaled else np.ones(4)
    d2 = np.sum(jac**2, axis=0) / v
    return np.linalg.solve(jac.T @ jac + LAMBDA * np.diag(d2), -g)


@pytest.mark.parametrize("name", list(BOXES))
@pytest.mark.parametrize("solver", ["trf", "auto", "lm"])
def test_first_step_uses_the_part_of_the_box_that_is_left(solver: str, name: str) -> None:
    """``"trf"`` and ``"auto"`` use the factors, ``"lm"`` does not."""
    result = _fit(solver, START, BOXES[name], Y, budget=Budget(max_iter=1))
    assert (result.n_iter, result.n_func_evals) == (1, 2)
    want = _first_step(BOXES[name], scaled=solver != "lm")
    np.testing.assert_allclose(_values(result) - START, want, rtol=0.0, atol=1e-13)
    if name != "one-sided":
        other = _first_step(BOXES[name], scaled=solver == "lm")
        assert np.max(np.abs(other - want)) > 1e-5


@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_the_factors_do_not_depend_on_the_parameter_scale(scale: float) -> None:
    r"""``Parameter.scale`` cancels in $D / \sqrt{v}$, and so in the step."""
    box = BOXES["two-sided"]
    result = _fit("trf", START, box, Y, scale=scale, budget=Budget(max_iter=1))
    want = _first_step(box, scaled=True)
    np.testing.assert_allclose(_values(result) - START, want, rtol=0.0, atol=1e-13)


@pytest.mark.parametrize("solver", ["lm", "trf", "geodesic", "dogleg", "newton-cg", "auto"])
@pytest.mark.parametrize("scale", [1.0, 0.1])
def test_a_start_away_from_the_bounds_is_left(solver: str, scale: float) -> None:
    """The gradient test uses the factors as well.

    The amplitude starts at 1 in a box from 0 to 10 and belongs at 3; all else is fixed. In
    units of the scale 0.1 the start is 10, the number of the upper bound. The data hold an odd
    part, which no height of the even peak can follow: the best height stays 3, and the sum of
    squares there is no matter of rounding.
    """
    result = _fit_height(solver, 3.0 * np.exp(-0.5 * X**2) + 0.01 * X, scale)
    assert result.success, result.termination
    assert result.parameters["g.amplitude"].value == pytest.approx(3.0, rel=1e-8)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="on exact data every further step is rejected until the evaluations are used up",
)
def test_dogleg_ends_with_success_on_exact_data() -> None:
    """The height is right, but the end depends on the last digits of the data.

    Twenty sets that differ in these digits only: on any platform some of them end with
    ``budget_exhausted``.
    """
    rng = np.random.default_rng(1)
    exact = 3.0 * np.exp(-0.5 * X**2)
    fits = [
        _fit_height("dogleg", exact * (1.0 + 1.1e-16 * rng.integers(-2, 3, X.size)), 1.0)
        for _ in range(20)
    ]
    for result in fits:
        if result.parameters["g.amplitude"].value != pytest.approx(3.0, rel=1e-12):
            pytest.fail("the height itself is wrong")
    assert all(result.success for result in fits)


@pytest.mark.parametrize(
    ("truth", "start"),
    [
        ((1.8, -3.5, 1.5, 1.9), (5.1, 3.6, 5.7, -0.4)),
        ((5.2, -3.0, 1.5, 1.5), (0.7, 4.4, 4.8, -0.6)),
    ],
)
def test_a_fit_that_needs_the_factors(
    truth: tuple[float, ...],
    start: tuple[float, ...],
) -> None:
    """From a wide peak on the wrong side only the scaled steps reach the data.

    ``"lm"`` is the same loop without the factors: its peak loses its height, which ends on the
    bound 0. ``"trf"`` finds the exact parameters, as ``scipy``'s method of that name does.
    """
    box = [(0.0, 10.0), (-6.0, 6.0), (0.2, 6.0), (-1.0, 5.0)]
    y = _model(np.array(truth))
    lower, upper = np.array(box).T
    oracle = scipy_optimize.least_squares(
        lambda t: _model(t) - y,
        start,
        jac=_jacobian,
        bounds=(lower, upper),
        method="trf",
    )
    np.testing.assert_allclose(oracle.x, truth, atol=1e-6)
    scaled = _fit("trf", np.array(start), box, y)
    assert scaled.success
    np.testing.assert_allclose(_values(scaled), truth, atol=1e-9)
    plain = _fit("lm", np.array(start), box, y)
    assert plain.parameters["g.amplitude"].value == 0.0
    assert plain.chi2 > 1.0
    assert not plain.success
