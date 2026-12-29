r"""Confidence and prediction bands of a fitted curve.

The expected bands come from NumPy and SciPy: the closed form of a straight line, and
$J \Sigma J^\mathsf{T}$ with derivatives by central differences of a curve written out here. The
statement of the bands is checked by simulation: how often they hold the true curve, and a new measurement.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import pytest
from scipy import stats
from spectrafit_core import (
    Budget,
    ExprEdge,
    FitGraph,
    FitOptions,
    FitResult,
    MeasurementData,
    ModelNodeSpec,
    Operator,
    Parameter,
    SpecError,
    bands,
    fit,
    fit_fast,
)
from spectrafit_core.batch import fit_batch
from spectrafit_core.compose import constant, gaussian, gaussian2d, linear

Array = npt.NDArray[np.float64]

ONE_SIGMA, TWO_SIGMA = 0.6827, 0.9545

_X = np.linspace(-5.0, 5.0, 300)
_TRUTH = np.array([1.0, -1.0, 0.5, 0.7, 0.8, 0.6, 0.1])
_KEYS = ["a.amplitude", "a.center", "a.sigma", "b.amplitude", "b.center", "b.sigma", "bg.c"]
_NOISE = 0.02


def _peak(x: Array, height: float, center: float, width: float) -> Array:
    return height * np.exp(-0.5 * ((x - center) / width) ** 2)


def _two_peaks(theta: Array, x: Array) -> Array:
    return _peak(x, *theta[:3]) + _peak(x, *theta[3:6]) + theta[6]


def _graph(theta: Array = _TRUTH) -> FitGraph:
    a, b = (dict(zip(("a", "c", "s"), part, strict=True)) for part in (theta[:3], theta[3:6]))
    return FitGraph(nodes=[gaussian("a", **a), gaussian("b", **b), constant("bg", c=theta[6])])


def _measured(seed: int, *, with_sigma: bool = False) -> MeasurementData:
    y = _two_peaks(_TRUTH, _X) + np.random.default_rng(seed).normal(0.0, _NOISE, _X.size)
    return MeasurementData(x=_X, y=y, sigma=np.full(_X.size, _NOISE) if with_sigma else None)


def _band_by_differences(
    curve: Callable[[Array, Array], Array],
    theta: Array,
    x_fit: Array,
    x: Array,
    variance: float,
) -> Array:
    r"""The standard error of the curve at ``x``: $J \Sigma J^\mathsf{T}$ by central differences."""

    def jacobian(at: Array) -> Array:
        steps = np.cbrt(np.finfo(float).eps) * np.maximum(np.abs(theta), 1.0)
        columns = [
            (curve(theta + d, at) - curve(theta - d, at)) / (2.0 * h)
            for h, d in zip(steps, np.diag(steps), strict=True)
        ]
        return np.column_stack(columns)

    of_fit, of_x = jacobian(x_fit), jacobian(x)
    covariance = variance * np.linalg.inv(of_fit.T @ of_fit)
    return np.sqrt(np.einsum("ip,pq,iq->i", of_x, covariance, of_x))


@pytest.mark.parametrize("with_sigma", [False, True], ids=["estimated", "known"])
def test_the_bands_hold_what_they_promise(with_sigma: bool) -> None:
    r"""1000 fits: the bands at 68.27 % and 95.45 % hold the curve and a new measurement that often.

    The mean over the grid is within three binomial standard errors of the level, and every point
    within three of them plus 0.02.
    """
    n = 1000
    levels = (ONE_SIGMA, TWO_SIGMA)
    truth = _two_peaks(_TRUTH, _X)
    held = np.zeros((2, 2, _X.size))
    for seed in range(n):
        data = _measured(seed, with_sigma=with_sigma)
        fresh = truth + np.random.default_rng([1, seed]).normal(0.0, _NOISE, _X.size)
        result = fit(_graph(), data)
        assert result.success, result.message
        for k, level in enumerate(levels):
            band = bands(_graph(), result, _X, level=level, sigma=_NOISE if with_sigma else None)
            for m, (inside, (low, high)) in enumerate(
                [(truth, band.confidence), (fresh, band.prediction)],
            ):
                held[m, k] += (low <= inside) & (inside <= high)
    rate = held / n
    for k, level in enumerate(levels):
        error = np.sqrt(level * (1.0 - level) / n)
        assert np.all(np.abs(rate[:, k].mean(axis=1) - level) <= 3.0 * error)
        assert np.all(np.abs(rate[:, k] - level) <= 3.0 * error + 0.02)


@pytest.mark.parametrize("with_sigma", [False, True])
def test_sigma_f_equals_the_band_by_central_differences(with_sigma: bool) -> None:
    data = _measured(1, with_sigma=with_sigma)
    result = fit(_graph(), data, FitOptions(tolerance=1e-12))
    theta = np.array([result.parameters[k].value for k in _KEYS])
    residuals = np.asarray(data.y) - _two_peaks(theta, _X)
    variance = _NOISE**2 if with_sigma else residuals @ residuals / (_X.size - theta.size)
    x = np.linspace(-7.0, 7.0, 141)
    band = bands(_graph(), result, x)
    want = _band_by_differences(_two_peaks, theta, _X, x, variance)
    np.testing.assert_allclose(band.sigma_f, want, rtol=1e-5)
    np.testing.assert_allclose(band.curve, _two_peaks(theta, x), rtol=1e-12)


def test_a_line_has_the_band_of_its_closed_form() -> None:
    r"""$s^2 (1/n + (x - \bar{x})^2 / S_{xx})$; the central differences give it too."""
    x_fit = np.linspace(0.0, 10.0, 40)
    y = 1.0 + 0.3 * x_fit + np.random.default_rng(7).normal(0.0, 0.1, x_fit.size)
    graph = FitGraph(nodes=[linear("l", slope=0.1, intercept=0.5)])
    result = fit(graph, MeasurementData(x=x_fit, y=y), FitOptions(solver="nnls"))
    x = np.linspace(-2.0, 12.0, 57)
    slope, intercept = np.polyfit(x_fit, y, 1)
    residuals = y - (intercept + slope * x_fit)
    variance = residuals @ residuals / (x_fit.size - 2)
    centred = x_fit - x_fit.mean()
    share = 1.0 / x_fit.size + (x - x_fit.mean()) ** 2 / (centred @ centred)
    band = bands(graph, result, x)
    np.testing.assert_allclose(band.sigma_f, np.sqrt(variance * share), rtol=1e-12)
    assert band.sigma_prediction is not None
    np.testing.assert_allclose(band.sigma_prediction, np.sqrt(variance * (1.0 + share)), rtol=1e-12)

    differences = _band_by_differences(
        lambda theta, at: theta[0] + theta[1] * at,
        np.array([intercept, slope]),
        x_fit,
        x,
        variance,
    )
    np.testing.assert_allclose(differences, np.sqrt(variance * share), rtol=1e-5)


@pytest.mark.parametrize("level", [0.5, ONE_SIGMA, 0.95, TWO_SIGMA, 0.9973])
def test_the_quantile_family_can_be_chosen(level: float) -> None:
    scaled = fit(_graph(), _measured(2))
    known = fit(_graph(), _measured(2, with_sigma=True))
    normal = stats.norm.ppf((1.0 + level) / 2.0)
    student = stats.t.ppf((1.0 + level) / 2.0, _X.size - 7)
    for result, is_scaled in ((scaled, True), (known, False)):
        default = bands(_graph(), result, _X, level=level)
        assert default.covariance_scaled is is_scaled
        assert default.quantile == ("t" if is_scaled else "normal")
        for quantile, want in (("normal", normal), ("t", student)):
            band = bands(_graph(), result, _X, level=level, quantile=quantile)
            assert band.quantile == quantile
            assert band.dof == _X.size - 7
            assert band.level == level
            assert band.factor == pytest.approx(want, rel=1e-12)
            low, high = band.confidence
            np.testing.assert_allclose(high - low, 2.0 * want * band.sigma_f, rtol=1e-12)
            np.testing.assert_array_equal(band.sigma_f, default.sigma_f)


def test_a_few_spare_points_widen_the_band_by_the_t_quantile() -> None:
    x = np.array([0.0, 1.0, 2.0, 3.0])
    graph = FitGraph(nodes=[linear("l", slope=1.0, intercept=0.0)])
    result = fit(graph, MeasurementData(x=x, y=np.array([0.1, 0.9, 2.2, 2.9])))
    band = bands(graph, result, x, level=0.95)
    assert band.dof == 2
    assert band.factor == pytest.approx(stats.t.ppf(0.975, 2), rel=1e-12)


@pytest.mark.parametrize("expression", ["a.sigma", "a.sigma * a.sigma + 0.25"])
def test_a_tie_gives_one_band_by_the_chain_rule_and_by_differences(expression: str) -> None:
    graph = _graph()
    tie = ExprEdge(target_node="b", target_param="sigma", expression=expression)
    tied = FitGraph(nodes=graph.nodes, expr_edges=[tie])
    data = _measured(3)
    exact, differenced = (
        fit(tied, data, FitOptions.model_validate({"jacobian": jacobian, "tolerance": 1e-12}))
        for jacobian in ("analytic", "finite_difference")
    )
    band = bands(tied, exact, _X)
    np.testing.assert_allclose(band.sigma_f, bands(tied, differenced, _X).sigma_f, rtol=1e-6)

    def curve(theta: Array, x: Array) -> Array:
        s = theta[2]
        width = s if expression == "a.sigma" else s * s + 0.25
        return _two_peaks(np.concatenate([theta[:5], [width], theta[5:]]), x)

    assert exact.covariance_param_order == [k for k in _KEYS if k != "b.sigma"]
    theta = np.array([exact.parameters[k].value for k in exact.covariance_param_order])
    assert exact.residual_variance is not None
    want = _band_by_differences(curve, theta, _X, _X, exact.residual_variance)
    np.testing.assert_allclose(band.sigma_f, want, rtol=1e-6)


def test_a_shared_width_gives_the_band_of_the_tie() -> None:
    """A shared parameter has a name of its own in the covariance."""
    data = _measured(4)
    nodes = _graph().nodes
    tie = ExprEdge(target_node="b", target_param="sigma", expression="a.sigma")
    tied = FitGraph(nodes=nodes, expr_edges=[tie])

    def share(node: ModelNodeSpec) -> ModelNodeSpec:
        own = {k: p for k, p in node.parameters.items() if k != "sigma"}
        return node.model_copy(update={"parameters": own, "shared": {"sigma": "width"}})

    shared = FitGraph(
        nodes=[share(nodes[0]), share(nodes[1]), nodes[2]],
        parameters={"width": Parameter(value=0.5)},
    )
    results = [fit(graph, data) for graph in (tied, shared)]
    assert "width" in results[1].covariance_param_order
    of_tie, of_shared = (
        bands(graph, result, _X) for graph, result in zip((tied, shared), results, strict=True)
    )
    np.testing.assert_allclose(of_shared.sigma_f, of_tie.sigma_f, rtol=1e-9)


def _kind(error: pytest.ExceptionInfo[SpecError]) -> str:
    return error.value.kind


def test_a_result_without_a_covariance_has_no_band() -> None:
    graph = _graph()
    result = fit(graph, _measured(5))
    far = np.array([2.0, -3.0, 0.9, 1.5, 3.0, 0.9, 0.5])
    for without in (
        result.model_copy(update={"covariance": None}),
        fit(_graph(far), _measured(5), FitOptions(budget=Budget(max_iter=1))),
        fit(graph, _measured(5), FitOptions(solver="varpro", ridge=0.1)),
    ):
        assert without.covariance is None
        with pytest.raises(SpecError, match="no covariance") as info:
            bands(graph, without, _X)
        assert _kind(info) == "no_covariance"

    # Two constants: neither has a variance of its own.
    twice = FitGraph(nodes=[constant("k", c=0.1), constant("m", c=0.2)])
    with pytest.raises(SpecError) as info:
        bands(twice, fit(twice, _measured(5)), _X)
    assert _kind(info) == "no_covariance"

    # The same beside a peak: the others have a variance, these two have none.
    beside = FitGraph(nodes=[*graph.nodes, constant("m", c=0.2)])
    partly = fit(beside, _measured(5))
    assert partly.covariance is not None
    with pytest.raises(SpecError, match=r"bg\.c.*no variance") as info:
        bands(beside, partly, _X)
    assert _kind(info) == "no_covariance"

    # A width on its bound: the covariance leaves out what it would add.
    held = FitGraph(nodes=[gaussian("a", a=1.0, c=-1.0, s=0.3, s_max=0.35), *graph.nodes[1:]])
    on_bound = fit(held, _measured(5), FitOptions(solver="trf"))
    assert on_bound.parameters["a.sigma"].at_bound is not None
    with pytest.raises(SpecError, match=r"a\.sigma") as info:
        bands(held, on_bound, _X)
    assert _kind(info) == "no_covariance"


def _line_data(n: int, sigma: float | None = None) -> MeasurementData:
    x = np.linspace(0.0, 10.0, 60)[:n]
    y = 1.0 + 0.3 * x + np.random.default_rng(n).normal(0.0, sigma or 0.1, n)
    return MeasurementData(x=x, y=y, sigma=None if sigma is None else np.full(n, sigma))


def test_a_noise_level_that_nothing_tells_gives_no_band() -> None:
    line = FitGraph(nodes=[linear("l", slope=0.1, intercept=0.5)])

    # A stored result whose covariance took sigma = 1 for the dataset without one, and estimated nothing.
    mixed = [_line_data(6, 5.0), _line_data(60)]
    robust = fit(line, mixed, FitOptions(solver="irls"))
    older = robust.model_copy(update={"noise_model": "partial_sigma"})
    assert older.covariance is not None
    for sigma in (None, 0.1):
        with pytest.raises(SpecError, match="fit again") as info:
            bands(line, older, [5.0], dataset=1, sigma=sigma)
        assert _kind(info) == "no_covariance"
    # irls estimates the noise level of that dataset as the other solvers do, and its bands follow the units of y.
    assert robust.noise_model == "partial_sigma_scaled"
    band, least_squares = (bands(line, r, [5.0], dataset=1) for r in (robust, fit(line, mixed)))
    assert band.prediction is not None
    np.testing.assert_allclose(band.sigma_f, least_squares.sigma_f, rtol=0.5)
    scaled = [
        mixed[0].model_copy(update={"y": 1e3 * np.ravel(mixed[0].y), "sigma": np.full(6, 5e3)}),
    ]
    scaled.append(mixed[1].model_copy(update={"y": 1e3 * np.ravel(mixed[1].y)}))
    start = FitGraph(nodes=[linear("l", slope=100.0, intercept=500.0)])
    larger = bands(start, fit(start, scaled, FitOptions(solver="irls")), [5.0], dataset=1)
    np.testing.assert_allclose(larger.sigma_f, 1e3 * np.asarray(band.sigma_f), rtol=1e-4)
    whole = fit(line, _line_data(60), FitOptions(solver="irls"))
    assert bands(line, whole, [5.0]).prediction is not None

    # As many points as free parameters: the residuals are zero whatever the noise is.
    exact = fit(line, _line_data(2))
    assert exact.residual_variance is None
    assert exact.covariance is not None
    with pytest.raises(SpecError, match="more points than free parameters") as info:
        bands(line, exact, [0.5, 10.0], sigma=0.1)
    assert _kind(info) == "no_covariance"
    # With sigma the noise level is known, and the same points are enough.
    x = np.ravel(_line_data(2).x)
    np.testing.assert_allclose(bands(line, fit(line, _line_data(2, 0.1)), x).sigma_f, 0.1)


def test_the_prediction_band_asks_for_the_noise_it_does_not_know() -> None:
    known = fit(_graph(), _measured(6, with_sigma=True))
    band = bands(_graph(), known, _X)
    assert band.sigma_prediction is None
    assert band.prediction is None
    noise = np.linspace(0.01, 0.03, _X.size)
    band = bands(_graph(), known, _X, sigma=noise)
    np.testing.assert_allclose(band.sigma_prediction, np.hypot(band.sigma_f, noise), rtol=1e-12)
    for wrong in (-0.1, 0.0, np.nan, np.inf, noise[:3]):
        with pytest.raises(SpecError):
            bands(_graph(), known, _X, sigma=wrong)

    estimated = fit(_graph(), _measured(6))
    assert estimated.residual_variance is not None
    band = bands(_graph(), estimated, _X)
    want = np.sqrt(band.sigma_f**2 + estimated.residual_variance)
    np.testing.assert_allclose(band.sigma_prediction, want, rtol=1e-12)


def _two_datasets(noise_scale: str) -> tuple[FitGraph, FitResult, list[MeasurementData]]:
    graph = FitGraph(
        nodes=[
            gaussian("p", a=1.0, c=0.1, s=0.6),
            constant("k0", dataset_index=0, c=0.1),
            constant("k1", dataset_index=1, c=0.4),
        ],
    )
    rng = np.random.default_rng(8)
    first = _peak(_X, 1.0, 0.0, 0.5) + 0.1 + rng.normal(0.0, 0.02, _X.size)
    second = _peak(_X, 1.0, 0.0, 0.5) + 0.5 + rng.normal(0.0, 0.1, _X.size)
    data = [MeasurementData(x=_X, y=first), MeasurementData(x=_X, y=second)]
    options = FitOptions.model_validate({"noise_scale": noise_scale})
    return graph, fit(graph, data, options), data


def test_a_joint_fit_has_a_band_for_each_dataset() -> None:
    graph, result, data = _two_datasets("per_dataset")
    with pytest.raises(SpecError, match="dataset") as info:
        bands(graph, result, _X)
    assert _kind(info) == "invalid_option"
    with pytest.raises(SpecError, match="dataset") as info:
        bands(graph, result, _X, dataset=2)
    assert _kind(info) == "dataset_index_out_of_range"
    band = bands(graph, result, _X, dataset=1)
    assert result.dataset_slices is not None
    np.testing.assert_allclose(band.curve, result.dataset_slices[1].best_fit, rtol=1e-12)
    scale = result.dataset_slices[1].noise_scale
    assert scale is not None
    np.testing.assert_allclose(band.sigma_prediction, np.hypot(band.sigma_f, scale), rtol=1e-12)

    theta = [result.parameters[k].value for k in ("p.amplitude", "p.center", "p.sigma", "k1.c")]
    covariance = np.asarray(result.covariance, float)
    order = [result.covariance_param_order.index(k) for k in ("p.amplitude", "p.center", "p.sigma")]
    order.append(result.covariance_param_order.index("k1.c"))
    z = (_X - theta[1]) / theta[2]
    shape = np.exp(-0.5 * z * z)
    slope = theta[0] * shape * z / theta[2]
    j = np.column_stack([shape, slope, slope * z, np.ones_like(_X)])
    want = np.sqrt(np.einsum("ip,pq,iq->i", j, covariance[np.ix_(order, order)], j))
    np.testing.assert_allclose(band.sigma_f, want, rtol=1e-9)
    assert len(data[1].y) == band.curve.size


def test_a_small_dataset_beside_a_large_one_needs_its_own_quantile() -> None:
    """With 2 spare points beside 400 points, a 95 % band holds in 81 %, and in 95 % with the quantile of its own."""
    rng = np.random.default_rng(5)
    x_large, x_small = np.linspace(0.0, 10.0, 400), np.linspace(0.0, 10.0, 4)
    graph = FitGraph(
        nodes=[
            linear("a", slope=1.0, intercept=0.0, dataset_index=0),
            linear("b", slope=1.0, intercept=0.0, dataset_index=1),
        ],
    )
    as_reported, with_own = [], []
    for _ in range(600):
        datasets = [
            MeasurementData(x=x_large, y=2.0 * x_large + 1.0 + rng.normal(0.0, 1.0, 400)),
            MeasurementData(x=x_small, y=0.5 * x_small + 4.0 + rng.normal(0.0, 3.0, 4)),
        ]
        result = fit(graph, datasets, FitOptions(noise_scale="per_dataset"))
        band = bands(graph, result, [5.0], level=0.95, dataset=1)
        assert result.dataset_slices is not None
        redundancy = result.dataset_slices[1].redundancy
        assert redundancy == pytest.approx(2.0, rel=1e-6)
        miss = abs(band.curve[0] - 6.5) / band.sigma_f[0]
        as_reported.append(miss <= band.factor)
        with_own.append(miss <= stats.t.ppf(0.975, redundancy))
    # The bounds are 4 standard errors of 600 draws around what the t distribution says.
    assert np.mean(as_reported) == pytest.approx(0.812, abs=0.064)
    assert np.mean(with_own) == pytest.approx(0.95, abs=0.036)


def test_a_curve_that_the_large_dataset_determines_has_the_right_band() -> None:
    """With the whole line in common, the band as reported holds in 95 % at the small dataset too."""
    rng = np.random.default_rng(7)
    x_large, x_small = np.linspace(0.0, 10.0, 400), np.linspace(0.0, 10.0, 4)
    graph = FitGraph(nodes=[linear("line", slope=1.0, intercept=0.0)])
    held = []
    for _ in range(600):
        datasets = [
            MeasurementData(x=x_large, y=2.0 * x_large + 1.0 + rng.normal(0.0, 1.0, 400)),
            MeasurementData(x=x_small, y=2.0 * x_small + 1.0 + rng.normal(0.0, 3.0, 4)),
        ]
        result = fit(graph, datasets, FitOptions(noise_scale="per_dataset"))
        band = bands(graph, result, [5.0], level=0.95, dataset=1)
        held.append(abs(band.curve[0] - 11.0) <= band.factor * band.sigma_f[0])
    # Four standard errors of 600 draws.
    assert np.mean(held) == pytest.approx(0.95, abs=0.036)


def test_a_band_needs_only_what_a_compact_result_has() -> None:
    data = _measured(9)
    want = bands(_graph(), fit(_graph(), data), _X)
    compact = fit_batch(_graph(), [data], compact=True)[0]
    assert isinstance(compact, FitResult)
    for result in (compact, fit_fast(_graph(), data)[0]):
        band = bands(_graph(), result, _X)
        np.testing.assert_array_equal(band.sigma_f, want.sigma_f)
        np.testing.assert_array_equal(band.curve, want.curve)


def test_a_dataset_that_the_result_does_not_show_is_refused() -> None:
    """A result of ``fit_fast`` has no ``dataset_slices``, which tell the number of datasets."""
    graph, full, data = _two_datasets("per_dataset")
    fast = fit_fast(graph, data, FitOptions(noise_scale="per_dataset"))[0]
    assert fast.dataset_slices is None
    # The free constant of dataset 1 has a variance, so there was such a dataset.
    band = bands(graph, fast, _X, dataset=1)
    np.testing.assert_array_equal(band.sigma_f, bands(graph, full, _X, dataset=1).sigma_f)
    assert band.prediction is None
    assert bands(graph, fast, _X, dataset=1, sigma=0.1).prediction is not None

    one = _measured(13)
    single = fit(_graph(), one)
    np.testing.assert_array_equal(bands(_graph(), single, _X, dataset=0).curve, single.best_fit)
    # A node of a dataset that was not there, without a free parameter, proves nothing. No fit
    # takes such a graph, but a result can be used with another graph than its own.
    held = constant("k", dataset_index=1, c=0.1)
    fixed = held.model_copy(update={"parameters": {"c": Parameter(value=0.1, vary=False)}})
    absent = FitGraph(nodes=[*_graph().nodes, fixed])
    for of, result, wrong in (
        (graph, fast, (2, 7, -1)),
        (graph, full, (2, -1)),
        (_graph(), single, (1, 5, -1)),
        (absent, single, (1, 2)),
    ):
        for dataset in wrong:
            with pytest.raises(SpecError, match="dataset") as info:
                bands(of, result, _X, dataset=dataset)
            assert _kind(info) == "dataset_index_out_of_range"


def test_a_surface_and_a_convolution_have_bands() -> None:
    side = np.linspace(-2.0, 2.0, 12)
    points = np.array([(u, v) for u in side for v in side])
    names = ("amplitude", "center_x", "center_y", "sigma_x", "sigma_y")
    start = dict(zip(names, (1.0, 0.1, -0.1, 0.8, 0.9), strict=True))
    surface = FitGraph(nodes=[gaussian2d("s", **start)])
    z = np.exp(-0.5 * (points[:, 0] ** 2 + points[:, 1] ** 2))
    z = z + np.random.default_rng(10).normal(0.0, 0.01, z.size)
    result = fit(surface, MeasurementData(x=points, y=z), FitOptions(return_leverage=True))
    band = bands(surface, result, points)
    np.testing.assert_allclose(band.curve, result.best_fit, rtol=1e-12)
    assert result.residual_variance is not None
    from_leverage = np.sqrt(result.residual_variance * np.asarray(result.leverage))
    np.testing.assert_allclose(band.sigma_f, from_leverage, rtol=1e-9)
    with pytest.raises(SpecError) as info:
        bands(surface, result, side)
    assert _kind(info) == "dimensionality_mismatch"

    nodes = [gaussian("p", a=1.0, c=0.1, s=0.5), constant("bg", c=0.0)]
    width = {"sigma": Parameter(value=0.4, vary=False)}
    kernel = Operator(id="k", kind="broaden", inputs=["p"], kernel="gaussian", parameters=width)
    blurred = FitGraph(nodes=nodes, operators=[kernel])
    y = _peak(_X, 0.8, 0.0, 0.6) + 0.1 + np.random.default_rng(11).normal(0.0, 0.01, _X.size)
    result = fit(blurred, MeasurementData(x=_X, y=y), FitOptions(return_leverage=True))
    assert result.residual_variance is not None
    band = bands(blurred, result, _X)
    from_leverage = np.sqrt(result.residual_variance * np.asarray(result.leverage))
    np.testing.assert_allclose(band.sigma_f, from_leverage, rtol=1e-9)


def test_wrong_arguments_are_refused() -> None:
    result = fit(_graph(), _measured(12))
    for level in (0.0, 1.0, -0.5, 68.27, np.nan):
        with pytest.raises(SpecError, match="level") as info:
            bands(_graph(), result, _X, level=level)
        assert _kind(info) == "invalid_option"
    other = FitGraph(nodes=_graph().nodes[:2])
    with pytest.raises(SpecError, match="free parameters") as info:
        bands(other, result, _X)
    assert _kind(info) == "invalid_option"
    assert bands(_graph(), result, np.array([])).curve.size == 0


@pytest.mark.parametrize("index", [7, 2**40, 2**64 - 2])
def test_a_large_dataset_index_costs_nothing(index: int) -> None:
    """A band of dataset 0 does not depend on how far the number of another dataset lies."""
    x = np.linspace(-3.0, 3.0, 60)
    y = 2.0 * np.exp(-0.5 * x**2) + 0.02 * np.random.default_rng(3).normal(size=x.size)
    peak = gaussian("g", amplitude=1.5, center=0.1, sigma=1.2)
    data = MeasurementData(x=x, y=y + 0.5)

    def graph_with(number: int) -> FitGraph:
        other = constant("far", dataset_index=number, c=0.5)
        held = other.model_copy(update={"parameters": {"c": Parameter(value=0.5, vary=False)}})
        return FitGraph(nodes=[peak, held])

    result = fit_fast(graph_with(0), data)[0]
    assert result.success

    def band(number: int) -> npt.NDArray[np.float64]:
        graph = graph_with(number)
        return np.asarray(bands(graph, result, x, dataset=0).sigma_f)

    np.testing.assert_array_equal(band(index), band(1))
