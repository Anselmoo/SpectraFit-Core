r"""Multi-start against ``scipy.optimize.least_squares`` from the same starts.

One Gaussian plus a constant is fitted to data with three peaks, so the sum of squares has one
minimum per peak and the start decides which one a fit reaches. ``scipy`` gets the model written
out in numpy, the same starts in the same order and the same box. Row ``i`` must be the minimum
that ``scipy`` finds from start ``i``, and the best row the best of ``scipy``'s runs.
"""

from __future__ import annotations

import numpy as np
import pytest
from spectrafit_core import FitGraph, FitOptions, FitResult, MeasurementData, Parameter
from spectrafit_core.models import ModelNodeSpec, ModelType
from spectrafit_core.multistart import fit_multistart

scipy_optimize = pytest.importorskip("scipy.optimize")

KEYS = ["g.amplitude", "g.center", "g.sigma", "k.c"]
LOWER = np.array([0.0, -12.0, 0.2, -5.0])
UPPER = np.array([20.0, 12.0, 3.0, 5.0])
PEAKS = ((3.0, -6.0, 0.8), (5.0, 0.5, 0.6), (2.0, 6.5, 1.0))
X = np.linspace(-10.0, 10.0, 301)
NOISE = 0.02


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


def _data() -> np.ndarray:
    """Three peaks with noise of a fixed seed.

    Returns:
        The data.
    """
    noise = NOISE * np.random.default_rng(20).standard_normal(X.size)
    return sum((_model(np.array([*peak, 0.0])) for peak in PEAKS), noise)


def _starts() -> np.ndarray:
    """Four starts beside each peak, the peaks in turn.

    Returns:
        One start per row.
    """
    rng = np.random.default_rng(21)
    return np.array(
        [
            [a * rng.uniform(0.6, 1.4), c + rng.uniform(-0.5, 0.5), s * rng.uniform(0.8, 1.3), 0.2]
            for _ in range(4)
            for a, c, s in PEAKS
        ],
    )


def _oracle(y: np.ndarray, starts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Run ``least_squares`` from every start.

    Returns:
        The minima, one per row, and their sums of squares.
    """
    runs = [
        scipy_optimize.least_squares(
            lambda t: _model(t) - y,
            start,
            bounds=(LOWER, UPPER),
            jac=_jacobian,
            x_scale="jac",
            xtol=1e-15,
            ftol=1e-15,
            gtol=1e-15,
        )
        for start in starts
    ]
    return np.array([run.x for run in runs]), np.array([2.0 * run.cost for run in runs])


@pytest.mark.parametrize("solver", ["lm", "trf", "geodesic", "dogleg", "newton-cg", "auto"])
def test_every_row_is_the_minimum_scipy_finds_from_its_start(solver: str) -> None:
    y, starts = _data(), _starts()
    values, squares = _oracle(y, starts)
    # The oracle itself: three different minima, reached in the order of the starts.
    nearest = np.argmin(np.abs(values[:, 1:2] - [c for _, c, _ in PEAKS]), axis=1)
    assert np.array_equal(nearest, np.tile([0, 1, 2], 4))
    assert np.min(np.diff(np.sort(squares[:3]))) > 1.0

    # The values in the graph are not used: every row takes them from its start.
    given = {
        key: Parameter(value=v, min=lo, max=hi)
        for key, v, lo, hi in zip(KEYS, (1.0, 11.0, 0.3, 0.0), LOWER, UPPER, strict=True)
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
    out = fit_multistart(graph, starts, MeasurementData(x=X, y=y), FitOptions(solver=solver))
    assert out.free_keys == KEYS
    rows = [row for row in out.rows if isinstance(row, FitResult)]
    assert len(rows) == len(starts)
    got = np.array([[row.parameters[key].value for key in KEYS] for row in rows])
    got_squares = np.sum(([_model(t) for t in got] - y) ** 2, axis=1)
    assert all(row.success for row in rows)
    np.testing.assert_allclose(got_squares, squares, rtol=1e-10)
    # The solvers stop on a relative change of S of 1e-12 and converge linearly here, as most of S
    # is misfit. An S within 1e-10 allows sqrt(1e-10 * dof) = 1.7e-4 standard errors.
    dof = X.size - len(KEYS)
    for row, want, square in zip(got, values, squares, strict=True):
        jac = _jacobian(want)
        stderr = np.sqrt(np.diag(np.linalg.inv(jac.T @ jac)) * square / dof)
        np.testing.assert_array_less(np.abs(row - want), 2e-4 * stderr)
    best = int(np.argmin([row.chi2 for row in rows]))
    assert best % 3 == int(np.argmin(squares)) % 3
    assert rows[best].chi2 == pytest.approx(float(np.min(squares)), rel=1e-10)
