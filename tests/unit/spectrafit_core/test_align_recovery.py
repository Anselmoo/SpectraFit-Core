r"""Alignment to a reference: shifts that were put into the data, their errors and the batch."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from functools import cache

import numpy as np
import pytest
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.stats import norm
from spectrafit_core import (
    Budget,
    FitOptions,
    FitResult,
    MeasurementData,
    OutOfTableError,
    ReferenceTable,
    SpecError,
)
from spectrafit_core.align import AlignModel, align, align_batch
from spectrafit_core.batch import BatchItemError, fit_batch

POINTS = 1000
STEP = 0.05
MARGIN = 10
SEEDS = 200
SHIFTS = [-2.0, -0.5, -0.3, 0.3, 0.5, 2.0]  # grid steps
SIGMA = 1.0 / 50.0
GRID = STEP * np.arange(-MARGIN, POINTS + MARGIN)
X = GRID[MARGIN:-MARGIN]


def _signal(x: np.ndarray) -> np.ndarray:
    """Three peaks, the highest 1, on a smooth step."""
    peaks = [(12.0, 0.6, 1.0), (15.5, 0.9, 0.55), (31.0, 1.4, 0.35)]
    curve = 0.1 * (1.0 + np.tanh((x - 14.0) / 2.0))
    for center, width, height in peaks:
        curve = curve + height * np.exp(-0.5 * ((x - center) / width) ** 2)
    return curve


TABLE = ReferenceTable(x=GRID.tolist(), y=_signal(GRID).tolist())


@cache
def _scans(steps: float) -> list[MeasurementData]:
    """The signal moved by a number of grid steps, each with its own noise."""
    clean = 1.3 * _signal(X - steps * STEP)
    sigma = np.full(POINTS, SIGMA)
    noise = [np.random.default_rng([seed, int(10 * steps) % 97]) for seed in range(SEEDS)]
    return [
        MeasurementData(x=X, y=clean + rng.normal(0.0, SIGMA, POINTS), sigma=sigma) for rng in noise
    ]


def _results(outcomes: list[FitResult | BatchItemError]) -> list[FitResult]:
    results = [o for o in outcomes if isinstance(o, FitResult)]
    assert len(results) == len(outcomes)
    return results


def test_shifts_and_their_errors() -> None:
    """1200 draws: the errors cover the true shift as often as a normal distribution says."""
    pulls = []
    for steps in SHIFTS:
        for result in _results(align_batch(_scans(steps), TABLE, compact=True)):
            assert result.success, result.message
            shift = result.parameters["reference.shift"]
            assert shift.stderr is not None
            pulls.append((shift.value - steps * STEP) / shift.stderr)
    assert len(pulls) == len(SHIFTS) * SEEDS
    for limit in (1.0, 2.0):
        share = norm.cdf(limit) - norm.cdf(-limit)
        covered = np.mean(np.abs(pulls) <= limit)
        assert abs(covered - share) <= 3.0 * np.sqrt(share * (1.0 - share) / len(pulls)), covered


@pytest.mark.parametrize("steps", SHIFTS)
def test_the_start_lies_within_half_a_step(steps: float) -> None:
    """A budget of one evaluation ends at the start, the smallest residual sum of the search."""
    options = FitOptions(budget=Budget(max_nfev=1))
    starts = [
        r.parameters["reference.shift"].value
        for r in _results(align_batch(_scans(steps), TABLE, options=options, compact=True))
    ]
    assert np.median(np.abs(np.array(starts) - steps * STEP)) <= 0.5 * STEP


@pytest.mark.parametrize("steps", SHIFTS)
def test_shift_and_error_match_scipy(steps: float) -> None:
    """The same least-squares problem in SciPy, with the interpolant of SciPy."""
    curve = PchipInterpolator(GRID, _signal(GRID))
    slope = curve.derivative()
    for scan in _scans(steps)[:20]:
        y = np.asarray(scan.y)
        solution = least_squares(
            lambda p, y=y: (p[0] * curve(X - p[1]) - y) / SIGMA,
            [1.3, steps * STEP],
            jac=lambda p: np.stack([curve(X - p[1]), -p[0] * slope(X - p[1])], axis=1) / SIGMA,
            xtol=1e-15,
            ftol=1e-15,
            gtol=1e-15,
            x_scale=[1.0, STEP],
        )
        error = np.sqrt(np.linalg.inv(solution.jac.T @ solution.jac)[1, 1])
        shift = align(scan, TABLE).parameters["reference.shift"]
        assert abs(shift.value - solution.x[1]) <= 1e-6 * STEP
        assert shift.stderr is not None
        assert abs(shift.stderr - error) <= 1e-4 * error


def _numbers(result: FitResult) -> bytes:
    """Every number of a result except its times, bit for bit."""
    parameters = [(p.value, p.stderr) for p in result.parameters.values()]
    groups: list[Sequence[float | None]] = [
        result.best_fit,
        result.residuals,
        result.init_fit,
        [result.chi2],
        *parameters,
    ]
    groups += result.covariance or []
    return b"".join(np.array(g, dtype=np.float64).tobytes() for g in groups)


@pytest.mark.parametrize("threads", [1, 2, 8])
def test_a_batch_equals_single_calls(threads: int) -> None:
    """Bit for bit and in input order, with a shift of its own in every scan."""
    scans = [scan for steps in SHIFTS for scan in _scans(steps)[:4]]
    model = AlignModel(offset=True)
    batch = _results(align_batch(scans, TABLE, model, threads=threads))
    assert [_numbers(r) for r in batch] == [_numbers(align(s, TABLE, model)) for s in scans]


def test_one_bad_scan_is_an_error_of_its_own() -> None:
    """The others are fitted, and the scan alone raises."""
    scans = _scans(0.3)[:5]
    y = np.array(scans[2].y)
    y[7] = np.nan
    bad = scans[2].model_copy(update={"y": y.tolist()})
    outcomes = align_batch([*scans[:2], bad, *scans[3:]], TABLE)
    assert [isinstance(o, BatchItemError) for o in outcomes] == [False, False, True, False, False]
    error = outcomes[2]
    assert isinstance(error, BatchItemError)
    assert error.index == 2
    assert "y" in error.message
    with pytest.raises(SpecError):
        align(bad, TABLE)


def _all_finish_within(
    seconds: float,
    workers: Sequence[threading.Thread],
    clock: Callable[[], float] = time.monotonic,
) -> bool:
    """Wait for ``workers`` until one common deadline, ``seconds`` from now by ``clock``."""
    deadline = clock() + seconds
    for worker in workers:
        worker.join(timeout=max(0.0, deadline - clock()))
    return not any(worker.is_alive() for worker in workers)


class _Paced(threading.Thread):
    """A thread that ends at ``end`` on the clock ``now``, which only waiting for it moves."""

    def __init__(self, now: list[float], end: float) -> None:
        super().__init__()
        self.now, self.end = now, end

    def join(self, timeout: float | None = None) -> None:
        wait = max(0.0, self.end - self.now[0])
        self.now[0] += wait if timeout is None else min(wait, timeout)

    def is_alive(self) -> bool:
        return self.now[0] < self.end


@pytest.mark.parametrize(("pace", "finish"), [(30.0, True), (31.0, False)])
def test_the_limit_of_the_threads_is_one_for_all(pace: float, finish: bool) -> None:
    """Four threads that end one after the other share the 120 s; they do not have them each."""
    now = [0.0]
    workers = [_Paced(now, pace * (i + 1)) for i in range(4)]
    assert _all_finish_within(120.0, workers, lambda: now[0]) is finish
    assert now == [120.0]


def test_four_threads_at_once() -> None:
    """Calls from several Python threads share the pool and finish."""
    scans = _scans(0.5)[:50]
    expected = [_numbers(r) for r in _results(align_batch(scans, TABLE))]
    found: list[list[bytes]] = []

    def work() -> None:
        found.append([_numbers(r) for r in _results(align_batch(scans, TABLE))])

    workers = [threading.Thread(target=work, daemon=True) for _ in range(4)]
    for worker in workers:
        worker.start()
    assert _all_finish_within(120.0, workers)
    assert found == [expected] * 4


def test_the_correlation_finds_the_right_minimum() -> None:
    """A fit from shift 0 ends in the wrong period of a wave under an envelope."""
    grid = np.linspace(-20.0, 20.0, 801)

    def wave(x: np.ndarray) -> np.ndarray:
        return np.cos(4.0 * x) * np.exp(-0.5 * (x / 4.0) ** 2)

    table = ReferenceTable(x=grid.tolist(), y=wave(grid).tolist())
    x = grid[200:-200]
    scan = MeasurementData(x=x, y=40.0 * wave(x - 3.3) + 5.0)
    model = AlignModel(offset=True)
    aligned = align(scan, table, model).parameters["reference.shift"].value
    assert abs(aligned - 3.3) <= 1e-3
    (plain,) = _results(fit_batch(model.graph(table), [scan]))
    assert abs(plain.parameters["reference.shift"].value - 3.3) > 1.0


def test_a_reference_on_the_same_grid() -> None:
    """There is no room to move, until ``max_shift`` leaves the ends of the scan out."""
    table = ReferenceTable(x=X.tolist(), y=_signal(X).tolist())
    y = _signal(X - 0.13)
    scan = MeasurementData(x=X, y=y)
    result = align(scan, table, AlignModel(max_shift=0.5))
    assert result.success, result.message
    shift = result.parameters["reference.shift"]
    assert abs(shift.value - 0.13) <= 1e-3
    assert (shift.min, shift.max) == (-0.5, 0.5)
    assert result.mask is not None
    assert np.flatnonzero(result.mask).tolist() == [*range(10), *range(990, 1000)]
    everything = align(scan, table)
    assert not everything.success
    assert everything.message.startswith("out_of_table")


def test_an_uneven_grid_in_any_order() -> None:
    """The search and the fit use the points as they are."""
    rng = np.random.default_rng(3)
    x = rng.permutation(np.sort(rng.uniform(X[0], X[-1], 400)))
    scan = MeasurementData(x=x, y=2.5 * _signal(x - 0.31))
    result = align(scan, TABLE)
    assert abs(result.parameters["reference.shift"].value - 0.31) <= 1e-3
    assert abs(result.parameters["reference.amplitude"].value - 2.5) <= 1e-2


def test_a_scan_beyond_the_reference_raises() -> None:
    """No shift brings all points into the table."""
    x = np.linspace(GRID[0] - 5.0, GRID[-1] + 5.0, 300)
    with pytest.raises(OutOfTableError):
        align(MeasurementData(x=x, y=_signal(x)), TABLE)


def test_the_node_must_have_a_free_shift() -> None:
    """The keyword of the batch names a node that can be moved."""
    graph = AlignModel().graph(TABLE)
    with pytest.raises(SpecError, match="no reference node with a free shift"):
        fit_batch(graph, _scans(0.3)[:1], align="other")
