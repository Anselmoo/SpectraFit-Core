"""Fits that never hold the whole Jacobian, `FitOptions(jacobian_mode=...)`, against the dense fit."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from pydantic import ValidationError
from scipy.optimize import curve_fit
from spectrafit_core import (
    BandedNoise,
    ExprEdge,
    FitGraph,
    FitOptions,
    FitResult,
    MeasurementData,
    Operator,
    Parameter,
    Relation,
    SpecError,
    describe,
    fit,
    fit_fast,
)
from spectrafit_core.batch import fit_batch
from spectrafit_core.compose import gaussian, gaussian2d, linear
from spectrafit_core.multistart import fit_multistart

Array = npt.NDArray[np.float64]

_PEAKS = ((3.0, -4.0, 0.5), (1.5, -1.8, 0.7), (4.0, 0.3, 0.4), (2.0, 2.4, 0.9), (2.5, 5.0, 0.6))
_NAMES = ("amplitude", "center", "sigma")


def _curve(x: Array, *values: float) -> Array:
    rows = np.reshape(values, (-1, 3))
    return np.asarray(sum(a * np.exp(-0.5 * ((x - c) / s) ** 2) for a, c, s in rows))


def _data(n: int = 100_000) -> tuple[Array, Array]:
    x = np.linspace(-8.0, 8.0, n)
    noise = np.random.default_rng(11).normal(0.0, 0.05, n)
    return x, _curve(x, *np.ravel(_PEAKS)) + noise


def _graph(n_peaks: int = 5) -> FitGraph:
    peaks = [_PEAKS[k % 5] for k in range(n_peaks)]
    nodes = [
        gaussian(f"g{k}", amplitude=1.05 * a, center=c + 0.05, sigma=1.05 * s)
        for k, (a, c, s) in enumerate(peaks)
    ]
    return FitGraph(nodes=nodes)


def _numbers(result: FitResult) -> tuple[Array, Array]:
    parameters = [result.parameters[f"g{k}.{name}"] for k in range(5) for name in _NAMES]
    stderr = [np.nan if p.stderr is None else p.stderr for p in parameters]
    return np.array([p.value for p in parameters]), np.array(stderr)


def test_five_peaks_in_100000_points_are_the_dense_fit() -> None:
    x, y = _data()
    data = MeasurementData(x=x, y=y)
    dense = fit(_graph(), data, FitOptions())
    chunked = fit(_graph(), data, FitOptions(jacobian_mode="chunked"))
    assert dense.success
    assert chunked.success == dense.success
    for got, want in zip(_numbers(chunked), _numbers(dense), strict=True):
        np.testing.assert_allclose(got, want, rtol=1e-9)


def test_the_chunked_fit_agrees_with_scipy() -> None:
    x, y = _data()
    start = np.ravel(_PEAKS)
    values, covariance = curve_fit(_curve, x, y, p0=start, xtol=1e-14, ftol=1e-14, gtol=1e-14)
    result = fit(_graph(), MeasurementData(x=x, y=y), FitOptions(jacobian_mode="chunked"))
    got, stderr = _numbers(result)
    # curve_fit takes its derivatives from finite differences.
    np.testing.assert_allclose(got, values, rtol=1e-6)
    np.testing.assert_allclose(stderr, np.sqrt(np.diag(covariance)), rtol=1e-4)


def _kind(graph: FitGraph, data: Any, options: FitOptions) -> str:
    with pytest.raises(SpecError) as caught:
        fit(graph, data, options)
    return str(caught.value.kind)


def test_a_graph_with_a_node_of_one_dataset_is_refused() -> None:
    x, y = _data(400)
    data = [MeasurementData(x=x, y=y), MeasurementData(x=x, y=y)]
    graph = _graph()
    graph.nodes[1].dataset_index = 1
    options = FitOptions(jacobian_mode="chunked")
    assert _kind(graph, data, options) == "chunked_unsupported_scoped"


def test_more_than_40_free_parameters_are_refused() -> None:
    x, y = _data(400)
    data, options = MeasurementData(x=x, y=y), FitOptions(jacobian_mode="chunked")
    assert _kind(_graph(14), data, options) == "chunked_unsupported_svd"


@pytest.mark.parametrize(
    "other",
    [
        {"solver": "varpro"},
        {"solver": "irls:huber"},
        {"solver": "global"},
        {"jacobian": "finite_difference"},
        {"objective": "poisson"},
        {"return_leverage": True},
        {"return_jacobian": True},
        {"noise_scale": "per_dataset"},
    ],
)
def test_what_needs_all_rows_is_refused_by_name(other: dict[str, Any]) -> None:
    x, y = _data(400)
    data = [MeasurementData(x=x, y=y), MeasurementData(x=x, y=y)]
    options = FitOptions(jacobian_mode="chunked", **other)
    assert _kind(_graph(), data, options) == "unsupported_by_solver"


@pytest.mark.parametrize("mode", ["chunked", "block_arrow"])
@pytest.mark.parametrize(
    ("part", "named"),
    [("relations", "relations"), ("operators", "operators"), ("noise", "correlated noise")],
)
def test_a_graph_or_noise_that_needs_all_rows_is_refused_by_name(
    part: str,
    named: str,
    mode: Any,
) -> None:
    x, y = _data(400)
    graph, data = _graph(), MeasurementData(x=x, y=y)
    match part:
        case "relations":
            order = Relation.ordered("g0.center", "g1.center")
            graph = graph.model_copy(update={"relations": [order]})
        case "operators":
            width = {"sigma": Parameter(value=0.2)}
            blur = Operator(
                id="res",
                kind="broaden",
                kernel="gaussian",
                inputs=["g0"],
                parameters=width,
            )
            graph = graph.model_copy(update={"operators": [blur]})
        case _:
            diagonals = [[0.0025] * 400, [0.001] * 399]
            noise = BandedNoise(bandwidth=1, diagonals=diagonals)
            data = MeasurementData(x=x, y=y, noise=noise)
    # Without the option the same request is a fit.
    fit(graph, data, FitOptions(solver="trf"))
    with pytest.raises(SpecError, match=named) as caught:
        fit(graph, data, FitOptions(solver="trf", jacobian_mode=mode))
    assert caught.value.kind == "unsupported_by_solver"


def test_describe_tells_the_route_and_the_refusal() -> None:
    options = FitOptions(jacobian_mode="chunked", solver="auto")
    told = describe(_graph(), [400], options=options)
    assert (told.solver, told.problems) == ("trf", ())
    told = describe(_graph(14), [400], options=options)
    assert [p.kind for p in told.problems] == ["chunked_unsupported_svd"]


def test_fit_fast_takes_the_option() -> None:
    x, y = _data(9_000)
    options = FitOptions(jacobian_mode="chunked")
    data = MeasurementData(x=x, y=y)
    fast, curve = fit_fast(_graph(), data, options)
    full = fit(_graph(), data, options)
    values = {key: p.value for key, p in full.parameters.items()}
    assert {key: p.value for key, p in fast.parameters.items()} == values
    np.testing.assert_array_equal(curve, full.best_fit)


def test_the_default_is_written_as_before() -> None:
    assert "jacobian_mode" not in json.loads(FitOptions().model_dump_json())
    written = json.loads(FitOptions(jacobian_mode="chunked").model_dump_json())
    assert (written["jacobian_mode"], written["schema_version"]) == ("chunked", "0.2")
    assert FitOptions.model_validate(written).jacobian_mode == "chunked"
    with pytest.raises(ValidationError):
        FitOptions.model_validate({"jacobian_mode": "sparse"})


def _global_fit(n_datasets: int = 20) -> tuple[FitGraph, list[MeasurementData]]:
    """Three peaks of all datasets, and one on a line in each."""
    shared = ((3.0, -6.0, 0.6), (2.0, 5.5, 0.8), (2.5, 1.5, 0.5))
    nodes = [
        gaussian(f"all{k}", amplitude=1.04 * a, center=c + 0.03, sigma=1.04 * s)
        for k, (a, c, s) in enumerate(shared)
    ]
    x = np.linspace(-10.0, 10.0, 300)
    rng = np.random.default_rng(29)
    data = []
    for d in range(n_datasets):
        own = (1.5 + 0.5 * np.sin(0.9 * d), -2.0 + 0.4 * np.cos(0.5 * d), 0.7)
        slope, intercept = 0.02 + 0.01 * np.sin(d), 1.0 + 0.3 * np.cos(1.3 * d)
        a, c, s = own
        peak = gaussian(f"own{d}", amplitude=1.04 * a, center=c + 0.03, sigma=1.04 * s)
        line = linear(f"line{d}", slope=0.8 * slope, intercept=0.9 * intercept)
        nodes += [node.model_copy(update={"dataset_index": d}) for node in (peak, line)]
        y = _curve(x, *np.ravel(shared), *own) + slope * x + intercept
        data.append(MeasurementData(x=x, y=y + rng.normal(0.0, 0.02, x.size)))
    return FitGraph(nodes=nodes), data


def test_a_joint_fit_in_blocks_is_the_dense_fit() -> None:
    graph, data = _global_fit()
    dense = fit(graph, data, FitOptions())
    blocks = fit(graph, data, FitOptions(jacobian_mode="block_arrow"))
    assert dense.success
    assert blocks.success
    assert blocks.covariance_param_order == dense.covariance_param_order
    assert len(dense.covariance_param_order or []) == 109
    for key, want in dense.parameters.items():
        assert blocks.parameters[key].value == pytest.approx(want.value, rel=1e-9, abs=0.0)
    got, wanted = np.array(blocks.covariance), np.array(dense.covariance)
    assert np.linalg.norm(got - wanted) <= 1e-8 * np.linalg.norm(wanted)


@pytest.mark.parametrize("threads", [2, 8])
def test_threads_do_not_change_a_bit(threads: int) -> None:
    graph, data = _global_fit(6)
    x, y = _data(30_000)
    for request in (
        (graph, data, FitOptions(jacobian_mode="block_arrow")),
        (_graph(), MeasurementData(x=x, y=y), FitOptions(jacobian_mode="chunked")),
    ):
        assert fit(*request, threads=threads).model_dump() == fit(*request, threads=1).model_dump()


def test_a_joint_fit_with_ties_is_refused_in_blocks() -> None:
    graph, data = _global_fit(3)
    tie = ExprEdge(target_node="own1", target_param="sigma", expression="own0.sigma")
    tied = graph.model_copy(update={"expr_edges": [tie]})
    options = FitOptions(jacobian_mode="block_arrow")
    assert _kind(tied, data, options) == "block_arrow_unsupported"
    assert _kind(_graph(), data, options) == "block_arrow_unsupported"
    told = describe(tied, [300] * 3, options=options)
    assert [p.kind for p in told.problems] == ["block_arrow_unsupported"]


def _assert_same_values(got: FitResult, want: FitResult) -> None:
    assert (got.success, got.dof) == (want.success, want.dof)
    for key, p in want.parameters.items():
        assert got.parameters[key].value == pytest.approx(p.value, rel=1e-9, abs=1e-12), key
        assert got.parameters[key].stderr == pytest.approx(p.stderr, rel=1e-8), key


def test_a_map_with_masked_points_is_the_dense_fit() -> None:
    side = np.linspace(-3.0, 3.0, 90)
    axes = np.array([axis.ravel() for axis in np.meshgrid(side, side)])
    a, cx, cy, sx, sy = 3.0, 0.4, -0.6, 0.8, 1.1
    clean = a * np.exp(-0.5 * (((axes[0] - cx) / sx) ** 2 + ((axes[1] - cy) / sy) ** 2))
    noise = np.random.default_rng(5).normal(0.0, 0.05, clean.size)
    mask = [i % 7 == 0 for i in range(clean.size)]
    data = MeasurementData(x=axes.T, y=clean + noise, mask=mask)
    graph = FitGraph(
        nodes=[
            gaussian2d(
                "spot",
                amplitude=3.3,
                center_x=0.44,
                center_y=-0.66,
                sigma_x=0.88,
                sigma_y=1.21,
            ),
        ],
    )
    dense = fit(graph, data, FitOptions())
    assert dense.success
    _assert_same_values(fit(graph, data, FitOptions(jacobian_mode="chunked")), dense)


def test_batches_and_multi_start_fits_take_the_option() -> None:
    x, y = _data(9_000)
    data = MeasurementData(x=x, y=y)
    dense, chunked = FitOptions(), FitOptions(jacobian_mode="chunked")
    wanted = fit(_graph(), data, dense)
    for item in fit_batch(_graph(), [data, data], chunked):
        assert isinstance(item, FitResult)
        _assert_same_values(item, wanted)
    order = wanted.covariance_param_order or []
    starts = [[wanted.parameters[key].value * factor for key in order] for factor in (1.02, 0.99)]
    for item in fit_multistart(_graph(), starts, data, chunked).rows:
        assert isinstance(item, FitResult)
        _assert_same_values(item, wanted)
