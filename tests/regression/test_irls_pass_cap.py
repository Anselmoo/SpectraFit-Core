r"""The reweighting passes of ``irls`` suffice for nearly every fit of the hard set.

The loop stops when the weights settle or after 100 passes. With the former cap of
20, 324 of the 504 fits below were stationary successes; 180 were refused, most of
them only because they were still on their way.

**Fits.** Starts drawn by ``draw_starts`` from seed 20261214, fitted to the EELS
window with three weights on two bounded models (the sampler and the measure of
``test_irls_success_implies_stationary.py``). The full set has 84 starts and runs
with ``-m slow`` (about 25 CPU minutes); by default the first 8 starts run, 48 fits.

**Floors.** Measured with 100 passes: 493 of 504. The floors leave room for another
platform and stay far above what 20 passes reach.
"""

from __future__ import annotations

import numpy as np
import pytest
from irls_starts import MODELS, SEED, SOLVERS, draw_starts
from spectrafit_core import FitOptions, MeasurementData, compose, constant, fit, gaussian
from test_irls_success_implies_stationary import Unit, _accepted, _run_units


def _check(n_starts: int, floor: int) -> None:
    units: list[Unit] = _run_units(
        [
            (i, start, solver, model)
            for i, start in enumerate(draw_starts(SEED, n_starts))
            for solver in SOLVERS
            for model in MODELS
        ],
    )
    solved = [u for u in units if u.result.success]
    false = [
        u.label
        for u in solved
        if u.result.stationarity is None
        or not _accepted(u.gn, u.result.stationarity.gn_decrease_rel)
    ]
    assert false == []
    assert len(solved) >= floor, f"{len(solved)} of {len(units)} fits succeed"


def test_nearly_every_hard_fit_settles() -> None:
    """The first 48 fits."""
    _check(n_starts=8, floor=44)


@pytest.mark.slow
def test_nearly_every_hard_fit_settles_on_the_full_set() -> None:
    """All 504 fits."""
    _check(n_starts=84, floor=480)


@pytest.mark.parametrize("solver", SOLVERS)
def test_an_ordinary_fit_succeeds(solver: str) -> None:
    """A peak with noise and outliers from a start near the truth: right values."""
    rng = np.random.default_rng(7)
    x = np.linspace(0.0, 20.0, 400)
    y = 20.0 + 100.0 * np.exp(-0.5 * ((x - 10.0) / 0.9) ** 2) + rng.normal(0.0, 3.0, x.size)
    y[rng.choice(x.size, 20, replace=False)] += 80.0
    graph = compose(
        [constant("b", c=18.0), gaussian("g", amplitude=90.0, center=10.2, sigma=1.0)],
    ).build()
    result = fit(graph, MeasurementData(x=x.tolist(), y=y.tolist()), FitOptions(solver=solver))
    assert result.success
    assert result.parameters["g.center"].value == pytest.approx(10.0, abs=0.05)
    assert result.parameters["g.amplitude"].value == pytest.approx(100.0, abs=4.0)
