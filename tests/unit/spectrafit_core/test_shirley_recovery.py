r"""A peak on its Shirley background, fitted together: width without bias, and its error honest.

The data come from the closed form: a Gaussian and $k$ times its integral over the higher kinetic
energies, written with the error function. The bounds on the coverage are those of 300 replicates at a level of
68.27 %, about two and a half standard errors of a proportion. The seed was set before the first run.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import erfc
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

SEED = 20261224
REPLICATES = 300
AMPLITUDE, CENTER, WIDTH, K, OFFSET = 1000.0, 284.8, 0.55, 0.12, 50.0
X = np.linspace(279.0, 291.0, 241)
AREA = AMPLITUDE * WIDTH * np.sqrt(2.0 * np.pi)
CURVE = (
    AMPLITUDE * np.exp(-0.5 * ((X - CENTER) / WIDTH) ** 2)
    + K * AREA * 0.5 * erfc(-(X - CENTER) / (np.sqrt(2.0) * WIDTH))
    + OFFSET
)
NOISE = np.sqrt(CURVE)


def _graph(*, background: bool) -> FitGraph:
    peak = ModelNodeSpec(
        id="peak",
        model_type="gaussian",
        parameters={
            "amplitude": Parameter(value=800.0),
            "center": Parameter(value=285.0),
            "sigma": Parameter(value=0.8, min=1e-3),
        },
    )
    offset = ModelNodeSpec(
        id="offset",
        model_type="constant",
        parameters={"c": Parameter(value=30.0)},
    )
    shirley = Operator(
        id="shirley",
        kind="shirley",
        inputs=["peak"],
        energy_axis="binding",
        parameters={"k": Parameter(value=0.05)},
    )
    return FitGraph(nodes=[peak, offset], operators=[shirley] if background else [])


def _fits(graph: FitGraph) -> list[FitResult]:
    rng = np.random.default_rng(SEED)
    noise = rng.normal(size=(REPLICATES, X.size)) * NOISE
    results = [
        fit(graph, MeasurementData(x=X, y=CURVE + e, sigma=NOISE), FitOptions(solver="trf"))
        for e in noise
    ]
    assert all(result.success for result in results)
    return results


def _bias(results: list[FitResult]) -> float:
    widths = [result.parameters["peak.sigma"].value for result in results]
    return abs(float(np.mean(widths)) - WIDTH) / WIDTH


def test_the_width_has_no_bias_and_covers_its_truth() -> None:
    results = _fits(_graph(background=True))
    assert _bias(results) < 0.01
    widths = [result.parameters["peak.sigma"] for result in results]
    covered = [abs(p.value - WIDTH) <= p.stderr for p in widths if p.stderr is not None]
    assert len(covered) == REPLICATES
    assert 0.62 <= np.mean(covered) <= 0.74
    fitted = np.median([result.parameters["shirley.k"].value for result in results])
    assert fitted == pytest.approx(K, rel=0.01)


def test_without_the_background_the_width_is_biased() -> None:
    assert _bias(_fits(_graph(background=False))) > 0.01
