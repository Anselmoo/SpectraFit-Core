r"""A line after post-collision interaction, broadened by the instrument, is found again.

The data are the closed form of the line, convolved with a Gaussian by a quadrature that has no part
of the engine in it, with noise of a known size.
"""

from __future__ import annotations

import numpy as np
from scipy.special import roots_hermite
from spectrafit_core import FitGraph, MeasurementData, Operator, Parameter, fit
from spectrafit_core.compose import pci_approx

X = np.linspace(-6.0, 14.0, 401)
TRUTH = {"amplitude": 3.0, "center": 2.0, "sigma": 0.4, "asymmetry": 0.35}
RESOLUTION = 0.25
FITS = 30


def _line(x: np.ndarray, amplitude: float, center: float, sigma: float, s: float) -> np.ndarray:
    r"""$\frac{A}{\sigma} \frac{S}{\sinh \pi S} \frac{e^{2S \arctan u}}{1 + u^2}$, of area $A$."""
    u = (x - center) / sigma
    height = amplitude / sigma * s / np.sinh(np.pi * s)
    return height * np.exp(2.0 * s * np.arctan(u)) / (1.0 + u**2)


def _broadened() -> np.ndarray:
    """The line at 120 nodes of a Gauss-Hermite rule for the Gaussian."""
    nodes, weights = roots_hermite(120)
    moved = X[:, None] - np.sqrt(2.0) * RESOLUTION * nodes
    return _line(moved, *TRUTH.values()) @ weights / np.sqrt(np.pi)


def test_a_broadened_pci_line_is_found_within_its_errors() -> None:
    curve = _broadened()
    # The height is 50 times the noise.
    noise = curve.max() / 50.0
    start = {"amplitude": 2.0, "center": 2.2, "sigma": 0.6, "asymmetry": 0.1}
    resolution = Operator(
        id="res",
        kind="broaden",
        kernel="gaussian",
        inputs=["line"],
        parameters={"sigma": Parameter(value=RESOLUTION, vary=False)},
    )
    graph = FitGraph(nodes=[pci_approx("line", **start)], operators=[resolution])
    inside = dict.fromkeys(TRUTH, 0)
    for seed in range(FITS):
        y = curve + np.random.default_rng(seed).normal(scale=noise, size=len(X))
        result = fit(graph, MeasurementData(x=X, y=y, sigma=np.full(len(X), noise)))
        assert result.success, seed
        for name, value in TRUTH.items():
            found = result.parameters[f"line.{name}"]
            inside[name] += abs(found.value - value) <= 3.0 * found.stderr
    assert min(inside.values()) >= 0.9 * FITS, inside


def test_without_the_broadening_the_line_is_too_wide() -> None:
    """The check above can fail: the bare line does not describe these data."""
    curve = _broadened()
    graph = FitGraph(nodes=[pci_approx("line", **TRUTH)])
    result = fit(graph, MeasurementData(x=X, y=curve, sigma=np.full(len(X), curve.max() / 50.0)))
    width = result.parameters["line.sigma"]
    assert width.value > TRUTH["sigma"] + 10.0 * width.stderr
