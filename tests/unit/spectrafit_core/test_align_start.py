r"""The start of an alignment lies in the lowest of several minima of the weighted residual sum."""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
import pytest
from scipy.interpolate import PchipInterpolator
from spectrafit_core import (
    FitOptions,
    FitResult,
    MeasurementData,
    ReferenceTable,
    SpecError,
    fit,
)
from spectrafit_core.align import AlignModel, align, align_batch
from spectrafit_core.batch import BatchItemError

SEEDS = 30
WIDE = np.linspace(-6.0, 16.0, 2201)
X = np.linspace(0.0, 10.0, 201)
NOISE = 0.02

Curve = Callable[[np.ndarray], np.ndarray]
Draw = tuple[float, MeasurementData]


def _line(x: np.ndarray, center: float, width: float) -> np.ndarray:
    return np.exp(-0.5 * ((x - center) / width) ** 2)


def _doublet(x: np.ndarray) -> np.ndarray:
    return _line(x, 4.0, 0.25) + 0.6 * _line(x, 6.0, 0.25)


def _four_lines(x: np.ndarray) -> np.ndarray:
    lines = [(2.5, 1.0), (4.5, 0.95), (6.5, 0.9), (8.5, 0.6)]
    return np.sum([height * _line(x, center, 0.2) for center, height in lines], axis=0)


def _table(curve: Curve, x: np.ndarray = WIDE) -> ReferenceTable:
    return ReferenceTable(x=x, y=curve(x))


def _with_uncertain_end(rng: np.random.Generator) -> Draw:
    """The last 20 points have a noise of 5 and say so."""
    shift = rng.uniform(-1.5, 1.5)
    sigma = np.where(np.arange(X.size) >= X.size - 20, 5.0, NOISE)
    y = _doublet(X - shift) + sigma * rng.normal(size=X.size)
    return shift, MeasurementData(x=X, y=y, sigma=sigma)


def _with_gap(rng: np.random.Generator, *, cut: bool) -> Draw:
    """A quarter of the axis has no points."""
    shift = rng.uniform(-1.5, 1.5)
    first = rng.uniform(1.5, 6.1)
    gap = (first < X) & (first + 2.4 > X)
    y = _four_lines(X - shift) + rng.normal(0.0, NOISE, X.size)
    sigma = np.full(X.size, NOISE)
    if cut:
        return shift, MeasurementData(x=X[~gap], y=y[~gap], sigma=sigma[~gap])
    return shift, MeasurementData(x=X, y=y, sigma=sigma, mask=gap.tolist())


def _in_a_window(rng: np.random.Generator) -> Draw:
    """One or two of the four lines are seen."""
    shift = rng.uniform(-1.5, 1.5)
    x = np.linspace(3.0, 5.0, 121)
    y = _four_lines(x - shift) + rng.normal(0.0, NOISE, x.size)
    return shift, MeasurementData(x=x, y=y, sigma=np.full(x.size, NOISE))


@pytest.mark.parametrize(
    ("curve", "draw", "scale"),
    [
        pytest.param(_doublet, _with_uncertain_end, True, id="large-sigma"),
        pytest.param(_four_lines, lambda rng: _with_gap(rng, cut=False), True, id="masked-gap"),
        pytest.param(_four_lines, lambda rng: _with_gap(rng, cut=True), True, id="cut-gap"),
        pytest.param(_four_lines, _in_a_window, False, id="fixed-height"),
    ],
)
def test_the_right_minimum_is_found(
    curve: Curve,
    draw: Callable[[np.random.Generator], Draw],
    *,
    scale: bool,
) -> None:
    """Every fit ends at the shift that was put in, with a chi2 that noise explains."""
    drawn = [draw(np.random.default_rng(1000 + seed)) for seed in range(SEEDS)]
    outcomes = align_batch([scan for _, scan in drawn], _table(curve), AlignModel(scale=scale))
    wrong = []
    for seed, ((shift, _), result) in enumerate(zip(drawn, outcomes, strict=True)):
        assert isinstance(result, FitResult)
        assert result.success, result.message
        found = result.parameters["reference.shift"].value
        if abs(found - shift) > 0.1 or result.reduced_chi2 > 2.0:
            wrong.append((seed, shift, found))
    assert wrong == []


def _residual_sums(
    scan: MeasurementData,
    curve: PchipInterpolator,
    shifts: np.ndarray,
    *,
    scale: bool,
    offset: bool,
) -> np.ndarray:
    """The smallest weighted residual sum at each shift, by least squares with a factor above 0."""
    x, y, weight = (np.asarray(v, dtype=float) for v in (scan.x, scan.y, scan.sigma))
    x, weight = x.ravel(), 1.0 / weight
    if scan.mask is not None:
        used = ~np.asarray(scan.mask)
        x, y, weight = x[used], y[used], weight[used]
    sums = []
    for shift in shifts:
        r = curve(x - shift)
        columns = ([r] if scale else []) + ([np.ones_like(r)] if offset else [])
        target = y if scale else y - r
        residual = target
        if columns:
            basis = np.stack(columns, axis=1) * weight[:, None]
            solution = np.linalg.lstsq(basis, target * weight, rcond=None)[0]
            residual = target - np.stack(columns, axis=1) @ solution
            if scale and solution[0] <= 0.0:
                sums.append(np.inf)
                continue
        sums.append(np.sum((residual * weight) ** 2))
    return np.array(sums)


@pytest.mark.parametrize("scale", [True, False])
@pytest.mark.parametrize("offset", [True, False])
def test_the_minimum_is_that_of_a_scan(*, scale: bool, offset: bool) -> None:
    """Uneven axes, noise of all sizes and a gap: no shift of a brute-force scan is better."""
    table = _table(_four_lines)
    curve = PchipInterpolator(table.x, table.y)
    shifts = np.arange(-5.9, 5.9, 0.02)
    for seed in range(8):
        rng = np.random.default_rng([seed, scale, offset])
        x = np.sort(rng.uniform(0.0, 10.0, 90))
        sigma = 10.0 ** rng.uniform(-2.0, 1.0, x.size)
        y = _four_lines(x - rng.uniform(-1.5, 1.5)) + sigma * rng.normal(size=x.size)
        mask = np.abs(x - rng.uniform(2.0, 8.0)) < 0.7
        scan = MeasurementData(x=x, y=y, sigma=sigma, mask=mask.tolist())
        result = align(scan, table, AlignModel(scale=scale, offset=offset))
        lowest = _residual_sums(scan, curve, shifts, scale=scale, offset=offset).min()
        assert result.chi2 <= lowest * (1.0 + 1e-9), seed


def test_similar_lines_in_precise_data() -> None:
    """Ten lines that differ by a thousandth of their height, and noise of a millionth.

    A fit from the shift that was put in is never better. Its curve is the interpolant, so that the
    model is exact.
    """
    lines = [(1.0 - i / 1000.0) * _line(WIDE, 0.5 + i, 0.04) for i in range(10)]
    table = ReferenceTable(x=WIDE, y=np.sum(lines, axis=0))
    curve = PchipInterpolator(table.x, table.y)
    x = np.linspace(3.0, 7.0, 137)
    graph = AlignModel().graph(table)
    worse = []
    for seed in range(40):
        rng = np.random.default_rng(seed)
        shift = rng.uniform(-1.5, 1.5)
        y = curve(x - shift) + rng.normal(0.0, 1e-6, x.size)
        scan = MeasurementData(x=x, y=y, sigma=np.full(x.size, 1e-6))
        graph.nodes[0].parameters["shift"].value = shift
        if align(scan, table).chi2 > fit(graph, scan, FitOptions(tolerance=1e-12)).chi2 + 4.0:
            worse.append(seed)
    assert worse == []


@pytest.mark.parametrize("offset", [False, True])
@pytest.mark.parametrize("ratio", [100.0, 200.0, 1e3, 1e4])
def test_a_few_very_precise_points_do_not_hide_the_minimum(ratio: float, offset: bool) -> None:
    """One to eight points with a far smaller sigma make the right minimum narrower than a step.

    No fit ends more than 4 above the residual sum of the true shift, factor and constant.
    """

    def curve(x: np.ndarray) -> np.ndarray:
        lines = _line(x, 4.0, 0.3) - _line(x, 4.7, 0.35)
        return lines + 0.4 * _line(x, 7.0, 0.3) - 0.5 * _line(x, 7.6, 0.3)

    table = _table(curve)
    exact = PchipInterpolator(table.x, table.y)
    scans, truth = [], []
    for seed in range(40):
        for precise in range(1, 9):
            rng = np.random.default_rng([seed, precise])
            shift = rng.uniform(-1.5, 1.5)
            sigma = np.full(X.size, NOISE)
            sigma[rng.choice(X.size, precise, replace=False)] /= ratio
            noise = rng.normal(size=X.size)
            scans.append(MeasurementData(x=X, y=exact(X - shift) + sigma * noise, sigma=sigma))
            truth.append(float(noise @ noise))
    results = align_batch(scans, table, AlignModel(offset=offset))
    ends = [r.chi2 if isinstance(r, FitResult) else np.inf for r in results]
    assert [
        i for i, (end, true) in enumerate(zip(ends, truth, strict=True)) if end > true + 4.0
    ] == []


def test_a_spectrum_upside_down_is_not_matched() -> None:
    """The factor stays above 0, so the result is no match and its fit is bad."""
    y = -_doublet(X - 0.7) + np.random.default_rng(1).normal(0.0, NOISE, X.size)
    scan = MeasurementData(x=X, y=y, sigma=np.full(X.size, NOISE))
    result = align(scan, _table(_doublet), AlignModel(offset=True))
    assert result.parameters["reference.amplitude"].value > 0.0
    assert abs(result.parameters["reference.shift"].value - 0.7) > 0.25
    assert result.reduced_chi2 > 10.0


def test_a_long_reference_is_searched_in_time() -> None:
    """20,000 points and 500,000 shifts; a search that tries each at every point takes 20 s."""

    def curve(x: np.ndarray) -> np.ndarray:
        return _line(x, 300000.0, 40.0) + 0.95 * _line(x, 303000.0, 40.0)

    x = np.arange(20000.0)
    rng = np.random.default_rng(1)
    scan = MeasurementData(x=x, y=1.7 * curve(x + 295000.4) + rng.normal(0.0, NOISE, x.size))
    table = _table(curve, np.arange(520001.0))
    begin = time.perf_counter()
    result = align(scan, table)
    assert time.perf_counter() - begin < 10.0
    shift = result.parameters["reference.shift"]
    assert shift.stderr is not None
    assert abs(shift.value + 295000.4) <= 5.0 * shift.stderr


def test_too_many_shifts_are_an_error() -> None:
    """The search never leaves shifts out in silence, and ``max_shift`` makes it possible."""

    def curve(x: np.ndarray) -> np.ndarray:
        return _line(x, 600000.0, 2.0)

    x = np.arange(599000.0, 601000.0)
    scan = MeasurementData(x=x, y=curve(x - 300.0))
    table = _table(curve, np.arange(1200001.0))
    (outcome,) = align_batch([scan], table)
    assert isinstance(outcome, BatchItemError)
    assert "cannot search every shift" in outcome.message
    result = align(scan, table, AlignModel(max_shift=500.0))
    assert abs(result.parameters["reference.shift"].value - 300.0) <= 1e-3
    with pytest.raises(SpecError, match=r"cannot search every shift.*max_shift"):
        align(scan, table)
