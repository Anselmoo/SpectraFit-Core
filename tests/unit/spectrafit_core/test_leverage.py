r"""The leverages and the weighted Jacobian a fit returns on request.

With the Jacobian $J_w$ of the weighted curve at the solution, the leverage of point $i$ is the
diagonal entry $h_i$ of $H = J_w (J_w^\mathsf{T} J_w)^{-1} J_w^\mathsf{T}$. The expected values
come from closed forms and from NumPy: the trace of a projection is its rank, and for a linear model
$H = Q Q^\mathsf{T}$ with the QR factor $Q$ of the design matrix.
"""

from __future__ import annotations

import json

import numpy as np
import numpy.typing as npt
import pytest
from spectrafit_core import (
    ExprEdge,
    FitGraph,
    FitOptions,
    FitResult,
    MeasurementData,
    ModelNodeSpec,
    Parameter,
    PayloadTooLargeError,
    SpecError,
    _core,
    describe,
    fit,
    fit_fast,
)
from spectrafit_core.batch import BatchItemError, fit_batch
from spectrafit_core.compose import constant, gaussian, linear

Array = npt.NDArray[np.float64]

_LEVERAGE = FitOptions(return_leverage=True)


def _peak(x: Array, height: float, center: float, width: float) -> Array:
    return height * np.exp(-0.5 * ((x - center) / width) ** 2)


def _leverage(result: FitResult) -> Array:
    assert result.leverage is not None
    return np.asarray(result.leverage)


def test_cooks_distance_ranks_outlier_first() -> None:
    r"""An outlier of $8\sigma$ at half height has the largest Cook distance in 190 of 200 fits.

    Half height is 1.18 widths from the centre. Three widths out the leverage is a few percent
    of its maximum, and no such rate can be asked for there.
    """
    x = np.linspace(-5.0, 5.0, 100)
    center, width, sigma = 0.03, 0.8, 0.02
    half_height = width * np.sqrt(2.0 * np.log(2.0))
    graph = FitGraph(nodes=[gaussian("p", amplitude=0.9, center=0.1, sigma=0.9)])
    first = 0
    for seed in range(200):
        side = 1.0 if seed % 2 else -1.0
        outlier = int(np.argmin(np.abs(x - (center + side * half_height))))
        y = _peak(x, 1.0, center, width) + np.random.default_rng(seed).normal(0.0, sigma, x.size)
        y[outlier] += 8.0 * sigma
        result = fit(graph, MeasurementData(x=x, y=y), _LEVERAGE)
        assert result.success, result.message
        assert result.residual_variance is not None
        h = _leverage(result)
        r = np.asarray(result.residuals)
        cook = r**2 * h / (3 * result.residual_variance * (1.0 - h) ** 2)
        first += int(np.argmax(cook)) == outlier
    assert first >= 190


def _peaks(n_peaks: int, background: ModelNodeSpec) -> tuple[FitGraph, Array, Array]:
    x = np.linspace(-8.0, 8.0, 240)
    centers = np.linspace(-6.0, 6.0, n_peaks) if n_peaks > 1 else np.zeros(1)
    nodes = [
        gaussian(f"p{i}", amplitude=0.9 + 0.1 * i, center=c + 0.05, sigma=0.7)
        for i, c in enumerate(centers)
    ]
    y = 0.2 + 0.01 * x + sum(_peak(x, 1.0 + 0.1 * i, c, 0.65) for i, c in enumerate(centers))
    return FitGraph(nodes=[*nodes, background]), x, y


@pytest.mark.parametrize("with_sigma", [False, True])
@pytest.mark.parametrize(
    ("n_peaks", "background"),
    [
        *((n, constant("bg", c=0.1)) for n in range(1, 6)),
        (3, linear("bg", slope=0.0, intercept=0.1)),
    ],
    ids=["1", "2", "3", "4", "5", "3-linear"],
)
def test_the_leverages_add_up_to_the_free_parameters(
    n_peaks: int,
    background: ModelNodeSpec,
    with_sigma: bool,
) -> None:
    graph, x, y = _peaks(n_peaks, background)
    y = y + np.random.default_rng(n_peaks).normal(0.0, 0.02, x.size)
    sigma = np.linspace(0.01, 0.04, x.size) if with_sigma else None
    result = fit(graph, MeasurementData(x=x, y=y, sigma=sigma), _LEVERAGE)
    assert result.success, result.message
    n_free = 3 * n_peaks + len(background.parameters)
    assert result.numerical_rank == n_free
    h = _leverage(result)
    assert h.shape == x.shape
    assert abs(h.sum() - n_free) <= 1e-10
    assert np.all((h >= 0.0) & (h <= 1.0 + 1e-12))


@pytest.mark.parametrize("solver", ["lm", "varpro", "nnls"])
@pytest.mark.parametrize("with_sigma", [False, True])
def test_a_line_has_the_leverages_of_its_qr_factor(solver: str, with_sigma: bool) -> None:
    x = np.linspace(0.0, 10.0, 50)
    y = 1.0 + 0.3 * x + np.random.default_rng(3).normal(0.0, 0.1, x.size)
    sigma = np.linspace(0.05, 0.2, x.size) if with_sigma else None
    result = fit(
        FitGraph(nodes=[linear("l", slope=0.1, intercept=0.5)]),
        MeasurementData(x=x, y=y, sigma=sigma),
        FitOptions(solver=solver, return_leverage=True),
    )
    design = np.column_stack([np.ones_like(x), x])
    if sigma is not None:
        design /= sigma[:, None]
    q, _ = np.linalg.qr(design)
    np.testing.assert_allclose(_leverage(result), np.sum(q * q, axis=1), rtol=0.0, atol=1e-12)


def _one_peak(n: int = 60) -> tuple[FitGraph, MeasurementData]:
    x = np.linspace(-4.0, 4.0, n)
    y = _peak(x, 1.0, 0.1, 0.8) + np.random.default_rng(1).normal(0.0, 0.02, n)
    graph = FitGraph(nodes=[gaussian("p", amplitude=0.9, center=0.0, sigma=0.9)])
    return graph, MeasurementData(x=x, y=y, sigma=np.full(n, 0.02))


def _raw(graph: FitGraph, data: MeasurementData, options: FitOptions) -> str:
    x, y = np.ravel(data.x), np.asarray(data.y)
    sigma = np.asarray(data.sigma)
    options_json = options.model_dump_json()
    return _core.fit_arrays(graph.model_dump_json(), x, y, sigma, [y.size], 1, options_json)


def test_leverage_absent_by_default_and_jacobian_payload_is_capped() -> None:
    graph, data = _one_peak()
    raw = _raw(graph, data, FitOptions())
    assert raw.count("leverage") == raw.count('"jacobian"') == 0
    result = fit(graph, data)
    assert result.leverage is None
    assert result.jacobian is None
    assert result.model_dump_json().count("leverage") == 0

    # Nothing else in the result depends on the request for them.
    asked = json.loads(_raw(graph, data, FitOptions(return_leverage=True, return_jacobian=True)))
    assert len(asked.pop("leverage")) == len(asked.pop("jacobian")) == len(data.y)
    assert asked == json.loads(raw)

    # Each comes only on its own request.
    only_jacobian = json.loads(_raw(graph, data, FitOptions(return_jacobian=True)))
    assert "jacobian" in only_jacobian
    assert "leverage" not in only_jacobian
    only_leverage = json.loads(_raw(graph, data, _LEVERAGE))
    assert "leverage" in only_leverage
    assert "jacobian" not in only_leverage

    for compact in (False, True):
        plain, full = (
            fit_batch(graph, [data, data], options, compact=compact)
            for options in (FitOptions(), _LEVERAGE)
        )
        for without, with_it in zip(plain, full, strict=True):
            assert isinstance(without, FitResult)
            assert isinstance(with_it, FitResult)
            assert without.leverage is None
            assert with_it.leverage == fit(graph, data, _LEVERAGE).leverage

    # 21 parameters at 100 001 points are 16.8e6 bytes, above the limit of 2^24.
    n = 100_001
    x = np.linspace(-1.0, 1.0, n)
    many = FitGraph(nodes=[gaussian(f"p{i}", a=1.0, c=0.1 * i, s=0.5) for i in range(7)])
    large = MeasurementData(x=x, y=np.zeros(n))
    with pytest.raises(PayloadTooLargeError) as info:
        fit(many, large, FitOptions(return_jacobian=True))
    error = info.value
    assert isinstance(error, SpecError)
    assert error.kind == "payload_too_large"
    assert error.bytes == 8 * n * 21
    assert error.bytes > error.limit == 2**24
    problems = describe(many, [n], options=FitOptions(return_jacobian=True)).problems
    assert [p.kind for p in problems] == ["payload_too_large"]
    # The limit is for the Jacobian alone, and one batch item does not stop the others.
    assert describe(many, [n], options=_LEVERAGE).problems == ()
    small = MeasurementData(x=x[:50], y=np.zeros(50))
    outcomes = fit_batch(many, [large, small], FitOptions(return_jacobian=True))
    assert [isinstance(o, BatchItemError) for o in outcomes] == [True, False]


def test_the_jacobian_is_the_derivative_of_the_weighted_curve() -> None:
    r"""Its columns are the closed forms, and with them $H$ gives the leverages."""
    graph, data = _one_peak()
    result = fit(graph, data, FitOptions(return_jacobian=True, return_leverage=True))
    assert result.leverage is not None
    assert result.covariance_param_order == ["p.amplitude", "p.center", "p.sigma"]
    a, c, s = (result.parameters[k].value for k in result.covariance_param_order)
    z = (np.ravel(data.x) - c) / s
    shape = np.exp(-0.5 * z * z)
    want = np.column_stack([shape, a * shape * z / s, a * shape * z * z / s]) / 0.02
    got = np.asarray(result.jacobian)
    np.testing.assert_allclose(got, want, rtol=0.0, atol=1e-12 * np.abs(want).max())
    covariance = np.linalg.inv(want.T @ want)
    hat = np.einsum("ip,pq,iq->i", want, covariance, want)
    np.testing.assert_allclose(result.leverage, hat, rtol=0.0, atol=1e-12)
    assert fit_fast(graph, data, FitOptions(return_jacobian=True))[0].jacobian == result.jacobian


def test_a_masked_point_has_no_leverage() -> None:
    graph, data = _one_peak()
    mask = [i % 7 == 0 for i in range(len(data.y))]
    kept = ~np.asarray(mask)
    options = FitOptions(return_leverage=True, return_jacobian=True)
    masked = fit(graph, data.model_copy(update={"mask": mask}), options)
    x, y, sigma = np.ravel(data.x), np.asarray(data.y), np.asarray(data.sigma)
    deleted = fit(graph, MeasurementData(x=x[kept], y=y[kept], sigma=sigma[kept]), options)
    assert _leverage(masked)[kept].tolist() == deleted.leverage
    assert np.asarray(masked.jacobian)[kept].tolist() == deleted.jacobian
    assert not _leverage(masked)[~kept].any()
    assert not np.asarray(masked.jacobian)[~kept].any()


def test_leverages_of_a_joint_fit_leave_the_spare_points_of_each_dataset() -> None:
    """The points of a dataset less its leverages are its ``redundancy``, on which its scale rests."""
    graph, data = _one_peak()
    x, y = np.ravel(data.x), np.asarray(data.y)
    rng = np.random.default_rng(4)
    sets = [
        MeasurementData(x=x, y=y),
        MeasurementData(x=x[::2], y=y[::2] + rng.normal(0, 0.05, 30)),
    ]
    result = fit(graph, sets, FitOptions(noise_scale="per_dataset", return_leverage=True))
    assert result.dataset_slices is not None
    first, second = np.split(_leverage(result), [x.size])
    for h, part in zip((first, second), result.dataset_slices, strict=True):
        assert part.redundancy == pytest.approx(h.size - h.sum(), rel=1e-12)


def test_undetermined_and_absent_parameters_take_no_point() -> None:
    graph, data = _one_peak()
    twice = FitGraph(nodes=[constant("a", c=0.1), constant("b", c=0.2)])
    result = fit(twice, data, _LEVERAGE)
    assert result.numerical_rank == 1
    assert _leverage(result).sum() == pytest.approx(1.0, abs=1e-12)

    fixed = {k: Parameter(value=p.value, vary=False) for k, p in graph.nodes[0].parameters.items()}
    still = FitGraph(nodes=[graph.nodes[0].model_copy(update={"parameters": fixed})])
    result = fit(still, data, FitOptions(return_leverage=True, return_jacobian=True))
    assert not _leverage(result).any()
    assert result.jacobian == [[]] * len(data.y)


@pytest.mark.parametrize("jacobian", ["analytic", "finite_difference"])
def test_a_tie_enters_the_leverage(jacobian: str) -> None:
    graph, x, y = _peaks(2, constant("bg", c=0.1))
    tied = FitGraph(
        nodes=graph.nodes,
        expr_edges=[ExprEdge(target_node="p1", target_param="sigma", expression="p0.sigma")],
    )
    y = y + np.random.default_rng(2).normal(0.0, 0.02, x.size)
    options = FitOptions.model_validate({"jacobian": jacobian, "return_leverage": True})
    result = fit(tied, MeasurementData(x=x, y=y), options)
    assert abs(_leverage(result).sum() - 6.0) <= 1e-10


def test_a_penalised_fit_refuses_the_leverages_and_gives_the_jacobian() -> None:
    graph, data = _one_peak()
    with pytest.raises(SpecError, match="return_leverage") as info:
        fit(graph, data, FitOptions(solver="varpro", ridge=0.1, return_leverage=True))
    assert info.value.kind == "invalid_option"
    penalised = FitOptions(solver="varpro", ridge=0.1, return_jacobian=True)
    assert np.shape(fit(graph, data, penalised).jacobian) == (len(data.y), 3)
