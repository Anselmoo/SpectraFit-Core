"""Derived quantities: delta-method standard errors against Monte Carlo.

A two-Gaussian fit with a fixed noise seed; 200000 parameter draws from
``N(theta_hat, C)``, with ``C`` the returned covariance in
``covariance_param_order``. The Monte Carlo standard deviation of every area and
FWHM is within 2 % of the reported ``stderr``. A standard error from ``diag(C)``
alone (no cross terms) misses the area by more than 2 %, so the comparison sees
the amplitude-width covariance.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from spectrafit_core import (
    FitGraph,
    FitResult,
    MeasurementData,
    ModelNodeSpec,
    ModelType,
    Parameter,
    fit,
)

N_DRAWS = 200_000
SQRT_2PI = math.sqrt(2.0 * math.pi)
GAUSS_FWHM = 2.0 * math.sqrt(2.0 * math.log(2.0))


def _gauss(x: np.ndarray, a: float, c: float, s: float) -> np.ndarray:
    return a * np.exp(-0.5 * ((x - c) / s) ** 2)


@pytest.fixture(scope="module")
def two_gaussian_fit() -> FitResult:
    rng = np.random.default_rng(20261129)
    x = np.linspace(-6.0, 6.0, 241)
    noise_sd = 0.05
    y = _gauss(x, 4.0, -1.0, 0.6) + _gauss(x, 2.5, 1.2, 0.9) + rng.normal(0.0, noise_sd, x.size)
    graph = FitGraph(
        nodes=[
            ModelNodeSpec(
                id="a",
                model_type=ModelType.GAUSSIAN,
                parameters={
                    "amplitude": Parameter(value=3.5),
                    "center": Parameter(value=-0.9),
                    "sigma": Parameter(value=0.5),
                },
            ),
            ModelNodeSpec(
                id="b",
                model_type=ModelType.GAUSSIAN,
                parameters={
                    "amplitude": Parameter(value=2.0),
                    "center": Parameter(value=1.0),
                    "sigma": Parameter(value=1.0),
                },
            ),
        ],
    )
    data = MeasurementData(x=x.tolist(), y=y.tolist(), sigma=[noise_sd] * x.size)
    result = fit(graph, data)
    assert result.success
    assert result.covariance is not None
    return result


def _draws(result: FitResult) -> dict[str, np.ndarray]:
    order = result.covariance_param_order
    assert order is not None
    theta = np.array([result.parameters[k].value for k in order])
    cov = np.array(result.covariance, dtype=float)
    rng = np.random.default_rng(7)
    samples = rng.multivariate_normal(theta, cov, size=N_DRAWS, method="cholesky")
    return {k: samples[:, i] for i, k in enumerate(order)}


def _mc_quantities(draws: dict[str, np.ndarray], node: str) -> dict[str, np.ndarray]:
    a = draws[f"{node}.amplitude"]
    s = draws[f"{node}.sigma"]
    return {
        "area": a * np.abs(s) * SQRT_2PI,
        "fwhm": GAUSS_FWHM * np.abs(s),
        "height": a,
    }


def test_delta_method_stderr_matches_monte_carlo(two_gaussian_fit: FitResult) -> None:
    draws = _draws(two_gaussian_fit)
    for node in ("a", "b"):
        for name, values in _mc_quantities(draws, node).items():
            entry = two_gaussian_fit.derived[f"{node}.{name}"]
            assert entry.stderr is not None, f"{node}.{name}"
            mc_sd = float(np.std(values, ddof=1))
            assert abs(mc_sd - entry.stderr) <= 0.02 * entry.stderr, (
                f"{node}.{name}: MC sd {mc_sd} vs reported {entry.stderr}"
            )


def test_diagonal_only_stderr_misses_the_area(two_gaussian_fit: FitResult) -> None:
    """Without the amplitude-width cross term the area error is off by > 2 %."""
    r = two_gaussian_fit
    order = r.covariance_param_order
    assert order is not None
    cov = np.array(r.covariance, dtype=float)
    for node in ("a", "b"):
        ia = order.index(f"{node}.amplitude")
        i_s = order.index(f"{node}.sigma")
        a = r.parameters[f"{node}.amplitude"].value
        s = r.parameters[f"{node}.sigma"].value
        grad_a = abs(s) * SQRT_2PI
        grad_s = a * math.copysign(1.0, s) * SQRT_2PI
        diag_only = math.sqrt(grad_a**2 * cov[ia, ia] + grad_s**2 * cov[i_s, i_s])
        reported = r.derived[f"{node}.area"].stderr
        assert reported is not None
        assert abs(diag_only - reported) > 0.02 * reported, node


def test_height_stderr_is_the_amplitude_stderr(two_gaussian_fit: FitResult) -> None:
    for node in ("a", "b"):
        amp = two_gaussian_fit.parameters[f"{node}.amplitude"]
        height = two_gaussian_fit.derived[f"{node}.height"]
        assert height.value == amp.value
        assert amp.stderr is not None
        assert height.stderr is not None
        assert math.isclose(height.stderr, amp.stderr, rel_tol=1e-12)
