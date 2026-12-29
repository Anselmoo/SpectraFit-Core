r"""Fits of counts by the maximum of their Poisson likelihood, `objective="poisson"`.

The design of the simulation is fixed: 200 channels, one Gaussian of width 20 channels on a constant
background of 1 count, 2000 spectra per height with fixed seeds, one start for all of them. The background
decides the sign of the bias of least squares and the width how many counts a fit sees, so other values
of the two ask other questions. The reference for single fits is the Cash statistic
$C = 2 \sum_i (m_i - y_i \ln m_i)$, written here in NumPy and minimised by SciPy.
"""

from __future__ import annotations

import math
from functools import cache
from typing import TYPE_CHECKING, Literal, NamedTuple

import numpy as np
import numpy.typing as npt
import pytest
from scipy.optimize import minimize
from scipy.stats import norm
from spectrafit_core import (
    Budget,
    FitGraph,
    FitOptions,
    FitResult,
    MeasurementData,
    SpecError,
    _core,
    bands,
    describe,
    evaluate,
    fit,
)
from spectrafit_core.batch import BatchItemError, fit_batch
from spectrafit_core.compose import constant, gaussian
from spectrafit_core.multistart import fit_multistart

if TYPE_CHECKING:
    from collections.abc import Callable

Array = npt.NDArray[np.float64]

_POISSON = FitOptions(objective="poisson")
_X = np.arange(200.0)
_CENTER, _WIDTH, _BACKGROUND = 100.3, 20.0, 1.0
_REPLICATES = 2000
#: Of the replicates of one height, how many may end without success.
_MAY_FAIL = 0.005
_COUNTS = (5.0, 20.0, 100.0)
_NAMES = ("p.amplitude", "p.center", "p.sigma", "b.c")


def _curve(theta: Array, x: Array = _X) -> Array:
    height, center, width, background = theta
    return height * np.exp(-0.5 * ((x - center) / width) ** 2) + background


def _derivatives(theta: Array, x: Array = _X) -> Array:
    height, center, width, _ = theta
    z = (x - center) / width
    shape = np.exp(-0.5 * z**2)
    return np.stack(
        [shape, height * shape * z / width, height * shape * z**2 / width, np.ones_like(x)],
    )


def _graph(height: float, center: float, width: float, background: float) -> FitGraph:
    peak = gaussian("p", amplitude=height, center=center, sigma=width)
    return FitGraph(nodes=[peak, constant("b", c=background)])


def _theta(result: FitResult) -> Array:
    return np.array([result.parameters[name].value for name in _NAMES])


class Simulation(NamedTuple):
    """The areas of the replicates at one height, over the true area."""

    likelihood: Array
    least_squares: Array
    stderr: Array
    failed: int


@cache
def _simulation(height: float) -> Simulation:
    truth = np.array([height, _CENTER, _WIDTH, _BACKGROUND])
    counts = np.random.default_rng([52, int(height)]).poisson(_curve(truth), (_REPLICATES, _X.size))
    spectra = counts.astype(float)
    graph = _graph(0.8 * height, 103.0, 17.0, 1.3)
    plain = [MeasurementData(x=_X, y=y) for y in spectra]
    weighted = [MeasurementData(x=_X, y=y, sigma=np.sqrt(np.maximum(y, 1.0))) for y in spectra]
    pairs = zip(
        fit_batch(graph, plain, _POISSON, compact=True),
        fit_batch(graph, weighted, compact=True),
        strict=True,
    )
    area = height * _WIDTH * math.sqrt(2.0 * math.pi)
    rows = []
    for by_likelihood, by_squares in pairs:
        assert not isinstance(by_likelihood, BatchItemError), by_likelihood
        assert not isinstance(by_squares, BatchItemError), by_squares
        if not (by_likelihood.success and by_squares.success):
            continue
        found = by_likelihood.derived["p.area"]
        assert found.stderr is not None
        rows.append((found.value, by_squares.derived["p.area"].value, found.stderr))
    ml, ls, stderr = np.array(rows).T / area
    return Simulation(ml, ls, stderr, _REPLICATES - len(rows))


@pytest.mark.parametrize("height", _COUNTS)
def test_area_bias(height: float) -> None:
    """The mean area is right to 1 %, or to three standard errors of the mean if that is more."""
    run = _simulation(height)
    assert run.failed <= _MAY_FAIL * _REPLICATES
    error = run.likelihood.std(ddof=1) / math.sqrt(run.likelihood.size)
    assert abs(run.likelihood.mean() - 1.0) <= max(0.01, 3.0 * error)


@pytest.mark.parametrize("height", [5.0, 20.0])
def test_least_squares_is_further_from_the_area(height: float) -> None:
    r"""Least squares with $\sigma = \sqrt{\max(y, 1)}$ has the larger bias on the same spectra."""
    run = _simulation(height)
    assert abs(run.least_squares.mean() - 1.0) > abs(run.likelihood.mean() - 1.0)
    paired = run.least_squares - run.likelihood
    assert abs(paired.mean()) > 3.0 * paired.std(ddof=1) / math.sqrt(paired.size)


@pytest.mark.parametrize(("multiple", "level"), [(1.0, 0.6827), (2.0, 0.9545)])
@pytest.mark.parametrize("height", _COUNTS)
def test_the_standard_errors_of_the_area_cover(
    height: float,
    multiple: float,
    level: float,
    record_property: Callable[[str, object], None],
) -> None:
    """The intervals of the area hold the truth as often as they say; at 5 counts it is only noted."""
    run = _simulation(height)
    covered = float(np.mean(np.abs(run.likelihood - 1.0) <= multiple * run.stderr))
    record_property(f"coverage_{level}_at_{height:g}_counts", covered)
    if height >= 20.0:
        assert abs(covered - level) <= 3.0 * math.sqrt(level * (1.0 - level) / run.stderr.size)


def _cash(theta: Array, y: Array) -> float:
    m = _curve(theta)
    if np.any(m <= 0.0):
        return math.inf
    return 2.0 * float(np.sum(m - y * np.log(m)))


def _cash_gradient(theta: Array, y: Array) -> Array:
    return 2.0 * _derivatives(theta) @ (1.0 - y / _curve(theta))


@pytest.mark.parametrize("seed", range(20))
def test_the_estimate_is_the_minimum_scipy_finds(seed: int) -> None:
    """All four parameters agree to a relative 1e-6 with a minimisation of the Cash statistic."""
    height = (5.0, 20.0, 100.0, 1000.0)[seed % 4]
    truth = np.array([height, _CENTER, _WIDTH, _BACKGROUND])
    y = np.random.default_rng([4, seed]).poisson(_curve(truth)).astype(float)
    start = truth * np.array([1.1, 1.001, 1.1, 1.2])
    bounds = [(1e-6, None)] * 4
    # The default stop of L-BFGS-B leaves the parameters wrong by up to 4e-4.
    tight = {"ftol": 1e-15, "gtol": 1e-12, "maxiter": 5000, "maxfun": 50000}
    best = minimize(
        _cash,
        start,
        args=(y,),
        jac=_cash_gradient,
        method="L-BFGS-B",
        bounds=bounds,
        options=tight,
    )
    result = fit(_graph(0.8 * height, 103.0, 17.0, 1.3), MeasurementData(x=_X, y=y), _POISSON)
    assert result.success, result.message
    np.testing.assert_allclose(_theta(result), best.x, rtol=1e-6)


def test_bins_without_a_count_add_twice_the_curve() -> None:
    r"""With 30 % empty bins everything is finite, and each of them adds $2 m_i$ to `chi2`."""
    truth = np.array([4.0, _CENTER, _WIDTH, 0.4])
    y = np.random.default_rng(30).poisson(_curve(truth)).astype(float)
    empty = y == 0.0
    assert np.mean(empty) >= 0.3
    result = fit(_graph(3.0, 103.0, 17.0, 0.6), MeasurementData(x=_X, y=y), _POISSON)
    assert result.success, result.message
    m = _curve(_theta(result))
    full, seen = m[~empty], y[~empty]
    with_counts = 2.0 * float(np.sum(full - seen + seen * np.log(seen / full)))
    assert math.isfinite(result.chi2)
    assert result.chi2 - with_counts == pytest.approx(2.0 * float(np.sum(m[empty])), rel=1e-10)
    assert all(p.stderr is not None and math.isfinite(p.stderr) for p in result.parameters.values())


_NARROW = ((20.0, 70.3, 12.0), (12.0, 125.0, 9.0))
_BROAD = ((20.0, 70.3, 20.0), (12.0, 125.0, 14.0))


def _two_peaks(
    peaks: tuple[tuple[float, float, float], ...],
) -> tuple[FitGraph, list[MeasurementData]]:
    """300 spectra of two peaks without a background, and a start with a free constant beside them."""
    curve = sum(a * np.exp(-0.5 * ((_X - m) / w) ** 2) for a, m, w in peaks)
    spectra = np.random.default_rng([52, 4]).poisson(curve, (300, _X.size)).astype(float)
    nodes = [
        gaussian(f"p{i}", amplitude=0.8 * a, center=m + 2.0, sigma=0.9 * w)
        for i, (a, m, w) in enumerate(peaks)
    ]
    graph = FitGraph(nodes=[*nodes, constant("b", c=0.3)])
    return graph, [MeasurementData(x=_X, y=y) for y in spectra]


@pytest.mark.parametrize("solver", ["lm", "trf", "geodesic", "dogleg", "newton-cg"])
@pytest.mark.parametrize("peaks", [_NARROW, _BROAD])
def test_a_curve_that_ends_at_zero_has_finite_statistics(
    peaks: tuple[tuple[float, float, float], ...],
    solver: str,
) -> None:
    """The likelihood pulls the constant down until the curve is 0 between the peaks, never below."""
    graph, spectra = _two_peaks(peaks)
    results = fit_batch(graph, spectra, FitOptions(objective="poisson", solver=solver))
    at_zero = failed = 0
    for data, result in zip(spectra, results, strict=True):
        assert isinstance(result, FitResult), result
        assert min(result.best_fit) >= 0.0
        values = {name: entry.value for name, entry in result.parameters.items()}
        assert min(evaluate(graph, values, data)) >= 0.0
        assert all(map(math.isfinite, (result.chi2, result.reduced_chi2, result.aic, result.bic)))
        at_zero += min(result.best_fit) < 1e-9
        failed += not result.success
    assert at_zero > 150
    if solver in {"lm", "trf"}:
        assert failed <= 0.05 * len(spectra)


def _counts(height: float, *seed: int) -> Array:
    truth = np.array([height, _CENTER, _WIDTH, _BACKGROUND])
    return np.random.default_rng([7, *seed]).poisson(_curve(truth)).astype(float)


def _data(y: Array, **more: object) -> MeasurementData:
    return MeasurementData.model_validate({"x": _X[: len(y)], "y": y, **more})


_START = _graph(16.0, 103.0, 17.0, 1.3)
_SOLVERS = ("lm", "lm-legacy", "trf", "geodesic", "dogleg", "newton-cg", "auto")


@pytest.mark.parametrize("jacobian", ["analytic", "finite_difference"])
@pytest.mark.parametrize("solver", _SOLVERS)
def test_every_solver_that_takes_counts_finds_the_same_maximum(
    solver: str,
    jacobian: Literal["analytic", "finite_difference"],
) -> None:
    """The gradient of the Cash statistic vanishes at the result of each of them."""
    y = _counts(20.0)
    options = FitOptions(solver=solver, objective="poisson", jacobian=jacobian)
    result = fit(_START, _data(y), options)
    assert result.success, result.message
    assert result.noise_model == "poisson"
    theta = _theta(result)
    information = (_derivatives(theta) / _curve(theta)) @ _derivatives(theta).T
    gradient = _cash_gradient(theta, y) / 2.0
    # The distance to the maximum in standard errors.
    assert math.sqrt(gradient @ np.linalg.solve(information, gradient)) < 1e-6


def test_the_statistics_are_those_of_the_deviance() -> None:
    """`chi2`, its derived numbers, the covariance, the leverages and the Jacobian from their formulas."""
    y = _counts(20.0)
    options = FitOptions(objective="poisson", return_leverage=True, return_jacobian=True)
    result = fit(_START, _data(y), options)
    theta = _theta(result)
    m = _curve(theta)
    seen = np.where(y > 0.0, y, 1.0)
    deviance = 2.0 * float(np.sum(m - y + y * np.log(seen / m)))
    assert result.chi2 == pytest.approx(deviance, rel=1e-10)
    assert result.reduced_chi2 == pytest.approx(deviance / 196.0, rel=1e-10)
    assert result.aic == pytest.approx(deviance + 8.0, rel=1e-10)
    assert result.bic == pytest.approx(deviance + 4.0 * math.log(200.0), rel=1e-10)
    assert result.rss == pytest.approx(float(np.sum((y - m) ** 2)), rel=1e-10)
    assert result.residual_variance is None

    names = result.covariance_param_order
    assert names is not None
    order = [names.index(name) for name in _NAMES]
    rows = _derivatives(theta) / np.sqrt(m)
    covariance = np.array(result.covariance, dtype=float)[np.ix_(order, order)]
    np.testing.assert_allclose(covariance, np.linalg.inv(rows @ rows.T), rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(
        np.abs(np.array(result.jacobian)[:, order]),
        np.abs(rows.T),
        atol=1e-12,
    )
    hat = np.einsum("ip,ij,jp->p", rows, covariance, rows)
    np.testing.assert_allclose(np.array(result.leverage), hat, rtol=1e-8)


def test_the_description_names_the_noise_of_counts() -> None:
    """`describe` says before the fit what `noise_model` the result will have."""
    assert describe(_START, [200], options=_POISSON).noise_model == "poisson"


def test_a_masked_point_does_not_decide_about_the_verdict() -> None:
    """Below 5 counts `explain` gives no goodness-of-fit verdict, but only a used point says so."""
    graph = _graph(16.0, 103.0, 17.0, 7.0)
    y = np.random.default_rng([7, 1]).poisson(_curve(np.array([20.0, _CENTER, _WIDTH, 8.0])))
    x, counts = np.append(_X, 200.0), np.append(y, 0).astype(float)
    result = fit(graph, MeasurementData(x=x, y=counts, mask=[False] * 200 + [True]), _POISSON)
    assert result.success
    assert min(result.best_fit) > 5.0
    low = [*result.best_fit[:-1], 1.0]
    assert "no goodness-of-fit verdict" not in result.model_copy(update={"best_fit": low}).explain()
    low = [1.0, *result.best_fit[1:]]
    assert "no goodness-of-fit verdict" in result.model_copy(update={"best_fit": low}).explain()


def test_a_slow_way_to_the_limit_is_finished() -> None:
    """A curve that creeps towards 0 between two peaks gets there, as passes that help are lengthened."""
    curve = sum(a * np.exp(-0.5 * ((_X - m) / w) ** 2) for a, m, w in _NARROW)
    y = np.random.default_rng([12, 199]).poisson(curve).astype(float)
    result = fit(_two_peaks(_NARROW)[0], _data(y), _POISSON)
    assert result.success, result.message


def test_bands_of_counts() -> None:
    """The band rests on the Fisher information and the normal distribution; new counts need `sigma`."""
    result = fit(_START, _data(_counts(20.0)), _POISSON)
    band = bands(_START, result, _X, level=0.95)
    theta = _theta(result)
    rows = _derivatives(theta)
    covariance = np.linalg.inv((rows / _curve(theta)) @ rows.T)
    np.testing.assert_allclose(
        band.sigma_f,
        np.sqrt(np.einsum("ip,ij,jp->p", rows, covariance, rows)),
        rtol=1e-8,
    )
    assert (band.quantile, band.covariance_scaled) == ("normal", False)
    assert band.factor == pytest.approx(norm.ppf(0.975), rel=1e-12)
    assert band.sigma_prediction is None
    noise = np.sqrt(band.curve)
    given = bands(_START, result, _X, level=0.95, sigma=noise)
    assert given.sigma_prediction is not None
    np.testing.assert_allclose(given.sigma_prediction, np.hypot(band.sigma_f, noise), rtol=1e-12)


def test_masked_points_and_several_datasets() -> None:
    """What is masked may be no count, and two datasets count like one with all their points."""
    y = _counts(20.0)
    whole = fit(_START, _data(y), _POISSON)
    parts = [
        MeasurementData(x=_X[:90], y=y[:90]),
        MeasurementData(
            x=np.append(_X[90:], 300.0),
            y=np.append(y[90:], -2.5),
            mask=[False] * 110 + [True],
        ),
    ]
    options = FitOptions(objective="poisson", return_leverage=True)
    split = fit(_START, parts, options)
    np.testing.assert_allclose(_theta(split), _theta(whole), rtol=1e-7)
    assert split.chi2 == pytest.approx(whole.chi2, rel=1e-10)
    assert split.dataset_slices is not None
    assert sum(piece.chi2 for piece in split.dataset_slices) == pytest.approx(split.chi2, rel=1e-12)
    assert all(piece.noise_scale is None for piece in split.dataset_slices)
    assert split.leverage is not None
    assert split.leverage[-1] == 0.0
    assert sum(split.leverage) == pytest.approx(4.0, rel=1e-9)


@pytest.mark.parametrize(
    ("height", "background"),
    [(16.0, -3.0), (-16.0, -3.0), (0.0, 0.0), (1e6, 1e3)],
)
def test_a_start_where_the_counts_are_impossible(height: float, background: float) -> None:
    """A curve below 0, or of 0, at the start is no obstacle, and neither is one far too high."""
    data = _data(_counts(20.0))
    result = fit(_graph(height, 103.0, 17.0, background), data, _POISSON)
    assert result.success, result.message
    np.testing.assert_allclose(_theta(result), _theta(fit(_START, data, _POISSON)), rtol=1e-6)


def test_a_multistart_fit_of_counts() -> None:
    """Every start reaches the deviance of the single fit, one with a curve below 0 included."""
    data = _data(_counts(20.0))
    starts = [[16.0, 103.0, 17.0, 1.3], [10.0, 90.0, 25.0, -3.0], [40.0, 110.0, 12.0, 4.0]]
    single = fit(_START, data, _POISSON)
    order = [_NAMES.index(key) for key in single.covariance_param_order or []]
    found = fit_multistart(_START, np.array(starts)[:, order], data, _POISSON)
    assert len(found.rows) == len(starts)
    for row in found.rows:
        assert isinstance(row, FitResult)
        assert row.noise_model == "poisson"
        assert row.chi2 == pytest.approx(single.chi2, rel=1e-10)


def test_a_curve_that_stays_below_zero_is_refused() -> None:
    """There is no likelihood anywhere within the bounds, and the error says where the curve is wrong."""
    graph = FitGraph(nodes=[constant("b", c=-2.0, c_max=-1.0)])
    with pytest.raises(SpecError, match="point 0 of those used, with 3") as caught:
        fit(graph, _data(np.full(10, 3.0)), _POISSON)
    assert caught.value.kind == "curve_not_positive"


def test_a_peak_without_a_background() -> None:
    """A background that wants to go below 0 ends at 0, on its bound or without standard errors."""
    shape = np.exp(-0.5 * ((_X - _CENTER) / 8.0) ** 2)
    data = _data(np.random.default_rng(9).poisson(20.0 * shape).astype(float))
    peak = gaussian("p", amplitude=16.0, center=103.0, sigma=7.0)
    alone = fit(FitGraph(nodes=[peak]), data, _POISSON)
    assert alone.success
    held = fit(FitGraph(nodes=[peak, constant("b", c=0.3, c_min=0.0)]), data, _POISSON)
    assert held.success
    assert held.parameters["b.c"].at_bound == "lower"
    for name in ("p.amplitude", "p.center", "p.sigma"):
        want, got = alone.parameters[name], held.parameters[name]
        assert got.value == pytest.approx(want.value, rel=1e-6)
        assert want.stderr is not None
        assert got.stderr == pytest.approx(want.stderr, rel=1e-5)

    free = fit(FitGraph(nodes=[peak, constant("b", c=0.3)]), data, _POISSON)
    assert free.chi2 == pytest.approx(alone.chi2, rel=1e-6)
    assert min(free.best_fit) >= 0.0
    assert free.covariance is None
    assert all(entry.stderr is None for entry in free.parameters.values())
    (warning,) = [w for w in free.warnings if w.kind == "covariance_ill_conditioned"]
    assert "b.c" in warning.message


@pytest.mark.parametrize(
    "solver",
    ["varpro", "nnls", "global", "irls", "irls:bisquare", "irls:cauchy"],
)
def test_a_solver_without_the_objective_refuses_it(solver: str) -> None:
    """`fit` and `describe` name the solver."""
    options = FitOptions(solver=solver, objective="poisson")
    with pytest.raises(SpecError, match=f"solver='{solver}") as caught:
        fit(_START, _data(_counts(20.0)), options)
    assert caught.value.kind == "unsupported_by_solver"
    (problem,) = describe(_START, [200], options=options).problems
    assert problem.kind == "unsupported_by_solver"


@pytest.mark.parametrize(
    ("more", "sigma", "named"),
    [
        ({}, np.ones(200), "sigma"),
        ({"noise_scale": "per_dataset"}, None, "noise_scale"),
        ({"ridge": 1.0}, None, "ridge"),
    ],
)
def test_options_that_contradict_the_objective(
    more: dict[str, object],
    sigma: Array | None,
    named: str,
) -> None:
    """A noise level or a penalty beside the likelihood is refused, not ignored."""
    options = FitOptions.model_validate({"objective": "poisson", **more})
    with pytest.raises(SpecError, match=f"does not go with {named}") as caught:
        fit(_START, _data(_counts(20.0), sigma=sigma), options)
    assert caught.value.kind == "invalid_option"


@pytest.mark.parametrize("wrong", [-1.0, 2.5])
def test_a_value_that_is_no_count_is_refused(wrong: float) -> None:
    """Negative and fractional values are named by their point."""
    y = _counts(20.0)
    y[17] = wrong
    with pytest.raises(SpecError, match=r"y\[17\] is not a count") as caught:
        fit(_START, _data(y), _POISSON)
    assert caught.value.kind == "not_a_count"


@pytest.mark.parametrize("limit", [1, 2, 8, 30])
def test_all_passes_share_the_budget(limit: int) -> None:
    """A fit that runs out of evaluations says so and stays within them."""
    options = FitOptions(objective="poisson", budget=Budget(max_nfev=limit))
    result = fit(_START, _data(_counts(20.0)), options)
    assert not result.success
    assert result.termination == "budget_exhausted"
    assert result.n_func_evals is not None
    assert result.n_func_evals <= limit
    assert result.stationarity is not None
    assert (result.covariance is not None) == result.stationarity.stationary


def test_a_request_without_the_objective_is_least_squares() -> None:
    """It is written as before, and the name of the default changes no byte of the result."""
    written = FitOptions().model_dump_json()
    assert "objective" not in written
    assert FitOptions.model_validate_json(written).objective == "least_squares"
    asked = _POISSON.model_dump(mode="json")
    assert (asked["objective"], asked["schema_version"]) == ("poisson", "0.2")
    assert FitOptions.model_validate(asked).objective == "poisson"

    graph, data = _START.model_dump_json(), _data(_counts(20.0)).model_dump_json()
    named = written[:-1] + ',"objective":"least_squares"}'
    assert _core.fit(graph, data, written) == _core.fit(graph, data, named)
