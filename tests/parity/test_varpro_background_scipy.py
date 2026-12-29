r"""VarPro with a ``constant`` or ``linear`` background against ``scipy.optimize.least_squares``.

Variable projection solves every parameter the model is linear in (peak
amplitudes and background coefficients) by linear least squares, so its
minimum is the joint least-squares minimum over all parameters. The oracle is
``scipy.optimize.least_squares`` (method ``"lm"``, MINPACK) on the same
model written out in numpy, started at the truth so that it lands in the
global minimum. ``solver="varpro"`` and ``solver="auto"`` are started at zero
background, the start at which a background used to drop out of the fit.

Tolerances: parameters to relative $10^{-6}$, $\chi^2$ to relative $10^{-8}$,
and equal degrees of freedom.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from numpy.testing import assert_allclose
from spectrafit_core import (
    FitGraph,
    FitOptions,
    MeasurementData,
    ModelNodeSpec,
    ModelType,
    Parameter,
    fit,
)

scipy_optimize = pytest.importorskip("scipy.optimize")

_X = np.linspace(-10.0, 10.0, 201)
_NOISE = 0.01 * np.random.default_rng(20261129).standard_normal(_X.size)


def _gaussian(x: np.ndarray, amplitude: float, center: float, sigma: float) -> np.ndarray:
    """Peak-height Gaussian, the kernel of ``ModelType.GAUSSIAN``.

    Returns:
        The curve at ``x``.
    """
    return amplitude * np.exp(-((x - center) ** 2) / (2.0 * sigma**2))


def _linear_model(theta: np.ndarray) -> np.ndarray:
    """Gaussian plus ``slope * x + intercept``; ``theta`` in key order.

    Returns:
        The model at the module grid.
    """
    amplitude, center, sigma, intercept, slope = theta
    return _gaussian(_X, amplitude, center, sigma) + slope * _X + intercept


def _constant_model(theta: np.ndarray) -> np.ndarray:
    """Gaussian plus a constant ``c``; ``theta`` in key order.

    Returns:
        The model at the module grid.
    """
    amplitude, center, sigma, c = theta
    return _gaussian(_X, amplitude, center, sigma) + c


def _graph(background: ModelNodeSpec) -> FitGraph:
    """A free Gaussian started off the truth plus ``background``.

    Returns:
        The graph.
    """
    peak = ModelNodeSpec(
        id="g",
        model_type=ModelType.GAUSSIAN,
        parameters={
            "amplitude": Parameter(value=3.0),
            "center": Parameter(value=0.0),
            "sigma": Parameter(value=1.5),
        },
    )
    return FitGraph(nodes=[peak, background])


_CASES: list[tuple[str, ModelNodeSpec, Callable[[np.ndarray], np.ndarray], list[float]]] = [
    (
        "linear",
        ModelNodeSpec(
            id="b",
            model_type=ModelType.LINEAR,
            parameters={"slope": Parameter(value=0.0), "intercept": Parameter(value=0.0)},
        ),
        _linear_model,
        [2.0, 0.5, 1.0, 1.0, 0.3],
    ),
    (
        "constant",
        ModelNodeSpec(
            id="b",
            model_type=ModelType.CONSTANT,
            parameters={"c": Parameter(value=0.0)},
        ),
        _constant_model,
        [2.0, 0.5, 1.0, 1.0],
    ),
]


@pytest.mark.parametrize("solver", ["varpro", "auto"])
@pytest.mark.parametrize(
    ("label", "background", "model", "truth"),
    _CASES,
    ids=[c[0] for c in _CASES],
)
def test_background_matches_scipy(
    solver: str,
    label: str,
    background: ModelNodeSpec,
    model: Callable[[np.ndarray], np.ndarray],
    truth: list[float],
) -> None:
    """Parameters, $\\chi^2$ and dof equal the scipy oracle's."""
    y = model(np.asarray(truth)) + _NOISE
    oracle = scipy_optimize.least_squares(
        lambda theta: model(theta) - y,
        np.asarray(truth),
        method="lm",
        xtol=1e-15,
        ftol=1e-15,
        gtol=1e-15,
    )
    background_keys = ["b.intercept", "b.slope"] if label == "linear" else ["b.c"]
    keys = ["g.amplitude", "g.center", "g.sigma", *background_keys]
    oracle_chi2 = float(np.sum(oracle.fun**2))

    result = fit(
        _graph(background),
        MeasurementData(x=_X.tolist(), y=y.tolist()),
        FitOptions(solver=solver),
    )

    assert result.success, f"{label}: {result.message}"
    assert result.stationarity is not None
    assert result.stationarity.stationary
    assert result.dof == _X.size - len(keys)
    assert_allclose(result.chi2, oracle_chi2, rtol=1e-8, err_msg=f"{label}: chi2")
    for key, expected in zip(keys, oracle.x, strict=True):
        assert_allclose(
            result.parameters[key].value,
            expected,
            rtol=1e-6,
            err_msg=f"{label}: {key}",
        )
