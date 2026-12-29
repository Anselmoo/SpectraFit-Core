r"""The first step of each local solver against an independent solution.

A fit with ``Budget(max_iter=1)`` ends after one accepted step, so its values are
$\theta_0 + \delta$ with a step $\delta$ that has a definition of its own. Model, Jacobian $J$
and residuals $r$ are written out in numpy here, and $\delta$ is computed another way than in the
solver:

* ``"lm"``: the damped system $(J^\top J + \lambda D^2)\,\delta = -J^\top r$ with
  $\lambda = 10^{-3}$ and the column norms of $J$ in $D$, solved as the least-squares problem of
  the stacked matrix $(J; \sqrt{\lambda} D)$. Three parameters take the Cholesky path of the
  solver, 42 the singular values.
* ``"geodesic"``: $\delta + \tfrac12 a$ with $(J^\top J + \lambda D^2)\,a = -J^\top r_{vv}$, where
  $r_{vv}$ comes from the residuals at $\theta_0 + \delta / 10$, and $\delta$ alone where
  $\lVert Da \rVert > \tfrac34 \lVert D\delta \rVert$.
* ``"dogleg"`` and ``"newton-cg"``: one iteration of ``scipy.optimize.minimize`` with
  ``method="dogleg"`` and ``"trust-ncg"`` on $\tfrac12 \lVert r \rVert^2$ in the coordinates
  $D\theta$, with the Hessian $J^\top J$ and the same radius. The radii end the step on the
  boundary before and after the first minimum along the gradient, and inside.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pytest
from spectrafit_core import (
    Budget,
    FitGraph,
    FitOptions,
    MeasurementData,
    ModelNodeSpec,
    ModelType,
    Parameter,
    fit,
)

scipy_optimize = pytest.importorskip("scipy.optimize")

NAMES = ("amplitude", "center", "sigma")
LAMBDA = 1e-3
PROBE = 0.1
LARGEST_ACCELERATION = 0.75


def _model(theta: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Sum of Gaussians of peak height, three parameters each.

    Returns:
        The curve.
    """
    a, c, s = theta.reshape(-1, 3).T[:, :, None]
    return np.sum(a * np.exp(-0.5 * ((x - c) / s) ** 2), axis=0)


def _jacobian(theta: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Derivatives of :func:`_model`, one column per parameter.

    Returns:
        The Jacobian.
    """
    a, c, s = theta.reshape(-1, 3).T[:, :, None]
    z = (x - c) / s
    shape = np.exp(-0.5 * z**2)
    return np.stack([shape, a * shape * z / s, a * shape * z**2 / s], axis=1).reshape(-1, x.size).T


def _first_step(
    solver: str,
    start: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    delta0: float | None = None,
) -> np.ndarray:
    """The values after one accepted step of ``solver``, less the start.

    Returns:
        The step.
    """
    nodes = [
        ModelNodeSpec(
            id=f"g{i:02d}",
            model_type=ModelType.GAUSSIAN,
            parameters={
                name: Parameter(value=float(v)) for name, v in zip(NAMES, row, strict=True)
            },
        )
        for i, row in enumerate(start.reshape(-1, 3))
    ]
    options = FitOptions(solver=solver, budget=Budget(max_iter=1), delta0=delta0)
    result = fit(FitGraph(nodes=nodes), MeasurementData(x=x, y=y), options)
    assert result.n_iter == 1
    # The start, the trial, and the probe of "geodesic": no trial was rejected.
    assert result.n_func_evals == (3 if solver == "geodesic" else 2)
    end = [result.parameters[f"{node.id}.{name}"].value for node in nodes for name in NAMES]
    return np.array(end) - start


def _damped(jac: np.ndarray, d: np.ndarray, r: np.ndarray) -> np.ndarray:
    r"""Minimiser of $\lVert J\delta + r \rVert^2 + \lambda \lVert D\delta \rVert^2$.

    Returns:
        The step.
    """
    stacked = np.vstack([jac, np.sqrt(LAMBDA) * np.diag(d)])
    return np.linalg.lstsq(stacked, -np.concatenate([r, np.zeros(d.size)]), rcond=None)[0]


def _peaks(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Data of ``n`` separate peaks and a start beside the truth.

    Returns:
        Start, grid and data.
    """
    k = np.arange(n)
    truth = np.column_stack([2.0 + k % 3, 5.0 * k, 0.8 + 0.1 * (k % 4)])
    offset = np.column_stack([0.3 - 0.2 * (k % 2), 0.2 - 0.1 * (k % 5), 0.1 + 0.05 * (k % 3)])
    x = np.linspace(-4.0, 5.0 * n, 40 * n + 1)
    return (truth + offset).ravel(), x, _model(truth.ravel(), x)


@pytest.mark.parametrize("n_peaks", [1, 14], ids=["cholesky", "singular values"])
def test_damped_step_equals_the_stacked_least_squares_solution(n_peaks: int) -> None:
    start, x, y = _peaks(n_peaks)
    jac = _jacobian(start, x)
    want = _damped(jac, np.linalg.norm(jac, axis=0), _model(start, x) - y)
    np.testing.assert_allclose(_first_step("lm", start, x, y), want, rtol=0.0, atol=1e-13 * x[-1])


@pytest.mark.parametrize("shift", [0.3, 1.2], ids=["taken", "dropped"])
def test_geodesic_step_adds_half_the_acceleration(shift: float) -> None:
    x = np.linspace(-6.0, 6.0, 121)
    start = np.array([2.5, 0.0, 1.0])
    y = _model(np.array([3.0, shift, 1.2]), x)
    jac = _jacobian(start, x)
    d = np.linalg.norm(jac, axis=0)
    r = _model(start, x) - y
    velocity = _damped(jac, d, r)
    probe = _model(start + PROBE * velocity, x) - y
    r_vv = 2.0 / PROBE * ((probe - r) / PROBE - jac @ velocity)
    acceleration = _damped(jac, d, r_vv)
    ratio = np.linalg.norm(d * acceleration) / np.linalg.norm(d * velocity)
    assert (ratio <= LARGEST_ACCELERATION) == (shift == 0.3)
    want = velocity + 0.5 * acceleration if ratio <= LARGEST_ACCELERATION else velocity
    np.testing.assert_allclose(_first_step("geodesic", start, x, y), want, rtol=1e-10)


@pytest.mark.parametrize("place", ["before the minimum", "after the minimum", "inside"])
@pytest.mark.parametrize(
    ("solver", "method"),
    [("dogleg", "dogleg"), ("newton-cg", "trust-ncg")],
)
def test_trust_region_step_equals_scipy(
    solver: str,
    method: str,
    place: Literal["before the minimum", "after the minimum", "inside"],
) -> None:
    x = np.linspace(-6.0, 6.0, 121)
    start = np.array([2.5, 0.2, 1.0])
    y = _model(np.array([2.2, 0.3, 1.3]), x)
    jac = _jacobian(start, x)
    d = np.linalg.norm(jac, axis=0)
    scaled = jac / d
    g = scaled.T @ (_model(start, x) - y)
    cauchy = float(np.linalg.norm(g) ** 3 / np.linalg.norm(scaled @ g) ** 2)
    newton = float(np.linalg.norm(np.linalg.lstsq(jac, _model(start, x) - y, rcond=None)[0] * d))
    assert cauchy < 0.8 * newton
    match place:
        case "before the minimum":
            radius = 0.6 * cauchy
        case "after the minimum":
            radius = 0.5 * (cauchy + newton)
        case "inside":
            radius = 2.0 * newton
    oracle = scipy_optimize.minimize(
        lambda z: 0.5 * np.sum((_model(z / d, x) - y) ** 2),
        start * d,
        jac=lambda z: _jacobian(z / d, x).T @ (_model(z / d, x) - y) / d,
        hess=lambda _: scaled.T @ scaled,
        method=method,
        options={"initial_trust_radius": radius, "max_trust_radius": 1e3, "maxiter": 1},
    )
    want = oracle.x - start * d
    length = float(np.linalg.norm(want))
    assert length == pytest.approx(radius, rel=1e-12) if place != "inside" else length < radius
    got = _first_step(solver, start, x, y, delta0=radius) * d
    np.testing.assert_allclose(got, want, rtol=0.0, atol=1e-12 * length)
