r"""The width of a line behind a known resolution function is recovered.

The data are Voigt profiles from SciPy, with the known $\sigma$ of a Gaussian resolution and a
Lorentzian line of half width $\gamma$, at a signal-to-noise ratio of 50. The model is a Lorentzian through a
Gaussian convolution. The seed was set before the first run.
"""

from __future__ import annotations

import numpy as np
from scipy.special import voigt_profile
from spectrafit_core import (
    FitGraph,
    FitOptions,
    FitResult,
    MeasurementData,
    ModelNodeSpec,
    Operator,
    Parameter,
    fit,
)

SEED = 20261223
REPLICATES = 200
SIGMA, GAMMA, CENTER = 0.3, 0.4, 0.13
X = np.linspace(-6.0, 6.0, 241)
PROFILE = voigt_profile(X - CENTER, SIGMA, GAMMA)
CURVE = PROFILE / PROFILE.max()
NOISE = 1.0 / 50.0


def _line() -> ModelNodeSpec:
    return ModelNodeSpec(
        id="line",
        model_type="lorentzian",
        parameters={
            "amplitude": Parameter(value=1.0),
            "center": Parameter(value=0.0),
            "sigma": Parameter(value=0.6, min=1e-3),
        },
    )


def _resolution() -> Operator:
    return Operator(
        id="resolution",
        kind="broaden",
        inputs=["line"],
        kernel="gaussian",
        parameters={"sigma": Parameter(value=SIGMA, vary=False)},
    )


def _fits(graph: FitGraph, curve: np.ndarray) -> list[FitResult]:
    rng = np.random.default_rng(SEED)
    noise = rng.normal(scale=NOISE, size=(REPLICATES, X.size))
    sigma = np.full_like(X, NOISE)
    return [
        fit(graph, MeasurementData(x=X, y=curve + e, sigma=sigma), FitOptions(solver="trf"))
        for e in noise
    ]


def _median_width(results: list[FitResult]) -> float:
    assert all(result.success for result in results)
    return float(np.median([result.parameters["line.sigma"].value for result in results]))


def test_the_lorentzian_width_is_recovered() -> None:
    results = _fits(FitGraph(nodes=[_line()], operators=[_resolution()]), CURVE)
    assert abs(_median_width(results) - GAMMA) <= 0.01 * GAMMA


def test_without_the_convolution_the_width_is_wrong() -> None:
    results = _fits(FitGraph(nodes=[_line()]), CURVE)
    assert abs(_median_width(results) - GAMMA) > 0.1 * GAMMA


def test_a_convolution_of_the_data_gives_a_wrong_width() -> None:
    """The resolution belongs into the model: applied to the data it broadens them once more."""
    kernel = np.exp(-0.5 * ((X - X.mean()) / SIGMA) ** 2)
    broader = np.convolve(CURVE, kernel / kernel.sum(), mode="same")
    results = _fits(FitGraph(nodes=[_line()]), broader)
    assert abs(_median_width(results) - GAMMA) > 0.1 * GAMMA
