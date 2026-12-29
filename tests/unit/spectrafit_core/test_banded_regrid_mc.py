r"""Coverage of the standard error of a peak width after a spectrum was interpolated onto another grid.

The points of the measured spectrum are independent. Linear interpolation a fraction $f$ of a step off gives each
new point the noise of two old ones, so neighbours share noise, with the covariance matrix
$\Sigma = \sigma^2 W W^\mathsf{T}$ for the weights $W$ with the rows $(1 - f, f)$. A fit that knows $\Sigma$ has to cover the
true width in 68.27 % of the spectra. The control, a fit with the right variances that takes the points as independent,
must not: were it to pass, the test would not see correlated noise at all.

The design was fixed before the first run: a peak of height 1 and width 0.6, steps of 0.1 from -5 to 5, noise of 0.05, 1000
spectra per shift from one seed, one start for all of them. The interval 0.62 to 0.74 leaves four standard
errors of a coverage on either side of 68.27 %.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest
from spectrafit_core import BandedNoise, FitGraph, FitResult, MeasurementData
from spectrafit_core.batch import fit_batch
from spectrafit_core.compose import gaussian

_STEP, _NOISE, _WIDTH = 0.1, 0.05, 0.6
_REPLICATES, _SEED = 1000, 34


@cache
def _coverage(shift: float) -> dict[str, float]:
    """The share of the spectra whose width lies within one standard error of the truth, for both fits."""
    x = np.arange(100) * _STEP - 5.0
    rows = np.arange(x.size - 1)
    weights = np.zeros((rows.size, x.size))
    weights[rows, rows], weights[rows, rows + 1] = 1.0 - shift, shift
    covariance = _NOISE**2 * weights @ weights.T
    noise = {
        "banded": BandedNoise(bandwidth=1, diagonals=[np.diag(covariance, -d) for d in (0, 1)]),
        "diagonal": None,
    }
    sigma = np.sqrt(np.diag(covariance))
    measured = np.exp(-0.5 * (x / _WIDTH) ** 2) + _NOISE * np.random.default_rng(_SEED).normal(
        size=(_REPLICATES, x.size),
    )
    grid = x[:-1] + shift * _STEP
    graph = FitGraph(nodes=[gaussian("g", amplitude=1.05, center=0.05, sigma=0.63)])
    covered = {}
    for name, given in noise.items():
        spectra = [
            MeasurementData(x=grid, y=y, noise=given, sigma=None if given else sigma)
            for y in measured @ weights.T
        ]
        inside = 0
        for result in fit_batch(graph, spectra, compact=True):
            assert isinstance(result, FitResult)
            width = result.parameters["g.sigma"]
            assert result.success, result.message
            assert width.stderr is not None
            inside += abs(width.value - _WIDTH) <= width.stderr
        covered[name] = inside / _REPLICATES
    return covered


@pytest.mark.parametrize("shift", [0.3, 0.5])
def test_the_banded_model_covers_the_width(shift: float) -> None:
    """With the covariance matrix the standard error is what it says."""
    assert 0.62 <= _coverage(shift)["banded"] <= 0.74, _coverage(shift)


@pytest.mark.parametrize("shift", [0.3, 0.5])
def test_the_diagonal_control_does_not(shift: float) -> None:
    """Without the correlation the same data give a standard error that is too small."""
    assert _coverage(shift)["diagonal"] < 0.60, _coverage(shift)
