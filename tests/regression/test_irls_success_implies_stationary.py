r"""``success=True`` from the IRLS solvers implies a stationary robust fit.

The outer loop of ``irls`` stops when the weights settle, and after 100 reweighting
passes even if they have not. Each pass ends stationary for the weights it was solved
with; that says nothing about the robust problem, whose weights are those of the
end point's own residuals. A success therefore has to pass the stationarity test
at the weights recomputed from the returned residuals.

**Fits.** The first 8 starts drawn by ``draw_starts`` from seed 20261214, each
fitted to the EELS window with ``irls:huber``, ``irls:bisquare`` and
``irls:cauchy`` on the bounded ``free`` and ``constrained`` (tied) models: 48
fits through the public ``fit``. They are a fixed subset of the 504 fits of 84
starts, which take about 14 CPU minutes; the subset takes about one.

**Measure.** ``gn_decrease_rel`` with ``robust_weights``, the numpy measure of
``test_lm_success_implies_stationary.py``: it shares no code with the engine and
computes the weights from the returned residuals. Before the engine measured at
the recomputed weights, 20 of the 48 fits (173 of the 504) were successes above
$10^{-6}$, up to $10^{-2}$.

**The band at the tolerance.** The two measures use different Jacobians (central
differences here, the kernels' or the solver's forward differences there), so
they can land on different sides of $10^{-6}$. On the same 84 starts fitted with
``lm`` and ``trf``, where both measure the same least-squares problem, the
independent measure exceeded the engine's by at most $4.3 \times 10^{-8}$ in
absolute terms wherever it was below $10^{-6}$. A success with an independent
measure in $(10^{-6}, 1.1 \times 10^{-6}]$, about twice that difference, is
therefore accepted, provided the engine's own measure is at least
$0.9 \times 10^{-6}$, so that the two do agree. Above $1.1 \times 10^{-6}$
nothing is accepted. The band was fixed from those least-squares fits before
this test was first run against the changed engine.

**Stopped while converging.** With the former cap of 20 passes, nine further fits of the
84 starts stopped with a stationary end point while the one before it was still at
$1.0$ to $2.4 \times 10^{-6}$. They succeed, now because their weights settle.

**Floor.** At least 20 of the 48 fits must succeed, so an engine that refuses
every fit does not pass. Before the change, 28 of them were stationary
successes.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np
import pytest
from irls_starts import MODELS, SEED, SOLVERS, draw_starts
from spectrafit_core import FitResult, MeasurementData, fit
from test_lm_success_implies_stationary import (
    GN_TOL,
    KEYS,
    _full,
    _graph,
    _options,
    _read_window,
    _ties,
    gn_decrease_rel,
    robust_weights,
)

N_STARTS = 8
BAND_INDEPENDENT = 1.1 * GN_TOL  # largest accepted independent measure of a success
BAND_ENGINE = 0.9 * GN_TOL  # the engine's measure a success inside the band must reach
MIN_SUCCESSES = 20
# (solver, model, start): settle after more than 20 passes.
LATE_FITS = (
    ("irls:bisquare", "free", 14),
    ("irls:bisquare", "free", 32),
    ("irls:huber", "free", 33),
    ("irls:bisquare", "free", 35),
    ("irls:cauchy", "constrained", 36),
    ("irls:huber", "free", 42),
    ("irls:bisquare", "free", 43),
    ("irls:bisquare", "free", 54),
    ("irls:cauchy", "free", 56),
)


class Unit(NamedTuple):
    """One fit with its independent measure at the recomputed weights."""

    label: str
    result: FitResult
    gn: float


def _accepted(gn: float, engine: float | None) -> bool:
    """Whether a success at the independent measure ``gn`` counts as stationary."""
    if gn <= GN_TOL:
        return True
    return gn <= BAND_INDEPENDENT and engine is not None and engine >= BAND_ENGINE


def _run_units(jobs: list[tuple[int, dict[str, float], str, str]]) -> list[Unit]:
    """The given fits, on up to four threads (``fit`` releases the GIL)."""
    x, y = _read_window()
    data = MeasurementData(x=x.tolist(), y=y.tolist())

    def run(job: tuple[int, dict[str, float], str, str]) -> Unit:
        i, start, solver, model = job
        result = fit(_graph(_full(start, _ties(model)), model), data, _options(solver))
        p = {key: float(result.parameters[key].value) for key in KEYS}
        r = np.asarray(result.residuals, dtype=float)
        finite = all(np.isfinite(v) for v in p.values()) and bool(np.all(np.isfinite(r)))
        gn = gn_decrease_rel(x, r, robust_weights(solver, r), p, model) if finite else float("inf")
        return Unit(f"{solver}-{model}-{i}", result, gn)

    with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        return list(pool.map(run, jobs))


@pytest.fixture(scope="module")
def units() -> list[Unit]:
    """The 48 fits."""
    return _run_units(
        [
            (i, start, solver, model)
            for i, start in enumerate(draw_starts(SEED, N_STARTS))
            for solver in SOLVERS
            for model in MODELS
        ],
    )


@pytest.mark.parametrize(
    ("gn", "engine", "accepted"),
    [
        (GN_TOL, 0.0, True),
        (float(np.nextafter(GN_TOL, 1.0)), BAND_ENGINE, True),
        (float(np.nextafter(GN_TOL, 1.0)), float(np.nextafter(BAND_ENGINE, 0.0)), False),
        (BAND_INDEPENDENT, GN_TOL, True),
        (float(np.nextafter(BAND_INDEPENDENT, 1.0)), GN_TOL, False),
        (BAND_INDEPENDENT, None, False),
        (float("nan"), GN_TOL, False),
    ],
)
def test_the_band_at_the_tolerance(gn: float, engine: float | None, accepted: bool) -> None:
    """The band accepts a success only where both measures sit at the tolerance."""
    assert _accepted(gn, engine) is accepted


def test_no_success_is_non_stationary(units: list[Unit]) -> None:
    """No success exceeds the tolerance at the weights of its own residuals."""
    bad = {}
    for label, result, gn in units:
        assert result.stationarity is not None, label
        if result.success and not _accepted(gn, result.stationarity.gn_decrease_rel):
            bad[label] = f"{gn:.3g} (engine {result.stationarity.gn_decrease_rel:.3g})"
    assert not bad, f"{len(bad)} of {len(units)} fits are non-stationary successes: {bad}"


def test_enough_fits_still_succeed(units: list[Unit]) -> None:
    """The engine does not pass by refusing the fits."""
    n = sum(unit.result.success for unit in units)
    assert n >= MIN_SUCCESSES, f"{n} of {len(units)} fits succeed, expected {MIN_SUCCESSES}"


def test_the_record_agrees_with_the_verdict(units: list[Unit]) -> None:
    """On these fits a refused converged stop says ``stationary=False``, a success ``True``.

    The second half holds for every fit. The first is not a general rule: a last
    pass that is not stationary at the weights it was solved with is refused
    even when its end point passes at the recomputed ones, and the record then
    says ``True``. None of these 48 fits ends that way.
    """
    for label, result, _ in units:
        record = result.stationarity
        assert record is not None, label
        if result.success:
            assert record.stationary, label
        elif (result.termination or "").startswith("converged"):
            assert not record.stationary, label


def test_fits_that_settle_late_are_successes() -> None:
    """The nine fits that were still converging after 20 passes are successes."""
    starts = draw_starts(SEED, 1 + max(i for _, _, i in LATE_FITS))
    units = _run_units([(i, starts[i], solver, model) for solver, model, i in LATE_FITS])
    assert [u.label for u in units if not u.result.success] == []
    assert max(u.gn for u in units) <= GN_TOL
