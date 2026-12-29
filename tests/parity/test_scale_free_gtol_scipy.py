r"""Scale-free stopping: spectrafit_core.fit() against scipy's MINPACK at any data scale.

The first-order stopping test of the Levenberg-Marquardt and trust-region drivers is
the MINPACK ``lmder`` cosine
$\max_i |v_i (J^\top r)_i| / (\lVert J_i \rVert \, \lVert r \rVert) \le$ ``gtol``, the
test ``scipy.optimize.least_squares(method='lm')`` runs. It has no units, so a fit of
the same data in other units must reach the same minimum. The absolute
$\lVert J^\top r \rVert_\infty \le$ ``gtol`` it replaced scaled as $S^2$ with the data
scale $S$: at $S = 10^{-12}$ every fit stopped at its start point.

Oracle: scipy ``least_squares(method='lm')`` (MINPACK, Moré, Garbow and Hillstrom
1980) with ``ftol = xtol = gtol = 1e-12``, on the same data and start. Tolerance: the
parameters (amplitudes and the constant divided by $S$) agree to a relative
$10^{-8}$, and $\chi^2 / S^2$ to a relative $10^{-13}$.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import least_squares
from spectrafit_core import (
    FitGraph,
    FitOptions,
    MeasurementData,
    ModelNodeSpec,
    ModelType,
    Parameter,
    fit,
)

X = np.linspace(-5.0, 5.0, 201)
_RNG = np.random.default_rng(20261204)
Y_UNIT = (
    np.exp(-((X - 0.3) ** 2) / (2 * 0.8**2))
    + 0.5 * np.exp(-((X - 2.0) ** 2) / (2 * 0.5**2))
    + 0.1
    + 0.01 * _RNG.standard_normal(X.size)
)
START = (0.9, 0.2, 0.7, 0.4, 2.1, 0.6, 0.08)
NAMES = ("g1.amplitude", "g1.center", "g1.sigma", "g2.amplitude", "g2.center", "g2.sigma", "c.c")
LINEAR = frozenset({"g1.amplitude", "g2.amplitude", "c.c"})
SCALES = (1e-12, 1e-8, 1e-4, 1.0, 1e4, 1e8)


def _model(theta: np.ndarray) -> np.ndarray:
    """Two Gaussians (height, centre, width) and a constant on ``X``.

    Args:
        theta (np.ndarray): The seven parameters in the order of ``NAMES``.

    Returns:
        np.ndarray: The model curve.
    """
    a1, c1, s1, a2, c2, s2, c = theta
    return (
        a1 * np.exp(-((X - c1) ** 2) / (2 * s1**2))
        + a2 * np.exp(-((X - c2) ** 2) / (2 * s2**2))
        + c
    )


def _graph(scale: float) -> FitGraph:
    """The start graph at data scale ``scale`` (linear start values scaled alike).

    Args:
        scale (float): The data scale $S$.

    Returns:
        FitGraph: Two Gaussians and a constant.
    """
    a1, c1, s1, a2, c2, s2, c = START

    def gaussian(node_id: str, amplitude: float, center: float, sigma: float) -> ModelNodeSpec:
        return ModelNodeSpec(
            id=node_id,
            model_type=ModelType.GAUSSIAN,
            parameters={
                "amplitude": Parameter(value=amplitude * scale),
                "center": Parameter(value=center),
                "sigma": Parameter(value=sigma),
            },
        )

    return FitGraph(
        nodes=[
            gaussian("g1", a1, c1, s1),
            gaussian("g2", a2, c2, s2),
            ModelNodeSpec(
                id="c",
                model_type=ModelType.CONSTANT,
                parameters={"c": Parameter(value=c * scale)},
            ),
        ],
    )


def _oracle(scale: float) -> tuple[dict[str, float], float]:
    r"""Fit with scipy's MINPACK LM at data scale ``scale``.

    Args:
        scale (float): The data scale $S$.

    Returns:
        tuple[dict[str, float], float]: Parameters in unit-scale terms and $\chi^2 / S^2$.
    """
    y = Y_UNIT * scale
    start = np.array([v * scale if n in LINEAR else v for n, v in zip(NAMES, START, strict=True)])
    sol = least_squares(
        lambda t: _model(t) - y,
        start,
        method="lm",
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
        max_nfev=20000,
    )
    assert sol.success, sol.message
    values = {n: (v / scale if n in LINEAR else v) for n, v in zip(NAMES, sol.x, strict=True)}
    return values, float(np.sum(sol.fun**2)) / scale**2


@pytest.mark.parametrize("solver", ["lm", "trf"])
@pytest.mark.parametrize("scale", SCALES)
def test_default_fit_matches_minpack_at_every_data_scale(solver: str, scale: float) -> None:
    """At default options the fit reaches scipy's MINPACK minimum at any data scale.

    Args:
        solver (str): The spectrafit solver.
        scale (float): The data scale $S$.
    """
    result = fit(_graph(scale), MeasurementData(x=X, y=Y_UNIT * scale), FitOptions(solver=solver))
    want, want_chi2 = _oracle(scale)
    assert result.success, result.message
    for name in NAMES:
        got = result.params[name].value
        got = got / scale if name in LINEAR else got
        assert got == pytest.approx(want[name], rel=1e-8), name
    chi2 = float(np.sum(np.asarray(result.residuals) ** 2)) / scale**2
    assert chi2 == pytest.approx(want_chi2, rel=1e-13)
