"""A fit without data, without nodes or for a dataset that does not exist is refused with a typed error."""

from __future__ import annotations

import json
from collections.abc import Callable
from itertools import product
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError
from spectrafit_core import (
    FitGraph,
    FitOptions,
    GlobalFitGraph,
    MeasurementData,
    Parameter,
    SpecError,
    _core,
    compose,
    constant,
    describe,
    evaluate,
    fit,
    fit_fast,
    gaussian,
    true_voigt,
)
from spectrafit_core.batch import BatchItemError, fit_batch
from spectrafit_core.multistart import fit_multistart

X = np.linspace(-4.0, 4.0, 41)
EMPTY = MeasurementData(x=[], y=[])
SOLVERS = ("lm", "lm-legacy", "trf", "dogleg", "irls:huber", "varpro", "global", "auto")


def _peak(center: float = 0.0, height: float = 2.0) -> MeasurementData:
    noise = 0.01 * np.cos(17.0 * X)
    return MeasurementData(x=X, y=height * np.exp(-0.5 * (X - center) ** 2) + noise)


def _node(name: str = "p", dataset: int | None = None, center: float = 0.1) -> Any:
    return gaussian(name, amplitude=1.5, center=center, sigma=1.1, dataset_index=dataset)


def _refused(call: Callable[[], object]) -> SpecError:
    with pytest.raises(SpecError) as caught:
        call()
    return caught.value


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("empty_at", [0, 1])
def test_a_dataset_without_points_is_refused(solver: str, empty_at: int) -> None:
    graph, options = FitGraph(nodes=[_node()]), FitOptions(solver=solver, seed=1)
    data = [_peak()] * empty_at + [EMPTY]
    for call in (fit, fit_fast):
        error = _refused(lambda call=call: call(graph, data, options))
        assert error.kind == "empty_data"
        assert f"dataset {empty_at}" in str(error)
    plan = describe(graph, [len(d.y) for d in data], options=options)
    assert [p.kind for p in plan.problems] == ["empty_data"]


def test_a_dataset_without_points_is_refused_by_every_entry_point() -> None:
    graph = FitGraph(nodes=[_node()])
    text, options = graph.model_dump_json(), FitOptions().model_dump_json()
    zero = np.zeros(0)
    assert _refused(lambda: fit_multistart(graph, [[1.0, 0.0, 1.0]], EMPTY)).kind == "empty_data"
    for call in (
        lambda: _core.fit(text, '{"x": [], "y": []}', options),
        lambda: _core.fit_arrays(text, zero, zero, None, [0], 1, options),
        lambda: _core.fit_arrays_numpy(text, zero, zero, None, [0], 1, options),
        lambda: _core.fit_multistart_arrays(
            text,
            np.ones((1, 3)),
            zero,
            zero,
            None,
            [0],
            1,
            options,
        ),
    ):
        assert _refused(call).kind == "empty_data"


@pytest.mark.parametrize("n_points", [1, 2])
def test_one_point_is_not_empty(n_points: int) -> None:
    data = MeasurementData(x=X[:n_points], y=np.arange(n_points, dtype=float) + 1.0)
    result = fit(FitGraph(nodes=[constant("c", c=0.5)]), data)
    assert result.parameters["c.c"].value == pytest.approx(np.mean(data.y))


def test_an_empty_list_of_datasets_is_refused() -> None:
    graph = FitGraph(nodes=[_node()])
    text, options = graph.model_dump_json(), FitOptions().model_dump_json()
    for call in (
        lambda: fit(graph, []),
        lambda: fit_fast(graph, []),
        lambda: fit_multistart(graph, [[1.0, 0.0, 1.0]], []),
        lambda: _core.fit(text, "[]", options),
    ):
        error = _refused(call)
        assert error.kind == "shape_mismatch"
        assert "at least one dataset" in str(error)
    assert fit_batch(graph, []) == []


@pytest.mark.parametrize(("index", "n_datasets"), [(i, n) for i, n in product(range(4), (1, 2, 3))])
def test_an_index_beyond_the_datasets_is_refused(index: int, n_datasets: int) -> None:
    graph = FitGraph(nodes=[_node("all"), constant("own", c=0.0, dataset_index=index)])
    data = [_peak()] * n_datasets
    plan = describe(graph, [X.size] * n_datasets)
    if index < n_datasets:
        assert plan.problems == ()
        assert fit(graph, data).success
        return
    assert [(p.kind, p.node) for p in plan.problems] == [("dataset_index_out_of_range", "own")]
    error = _refused(lambda: fit(graph, data))
    assert (error.kind, error.node) == ("dataset_index_out_of_range", "own")
    assert f"dataset_index {index}" in str(error)
    assert f"the largest index is {n_datasets - 1}" in str(error)


@pytest.mark.parametrize("solver", SOLVERS)
def test_every_solver_refuses_the_index_alike(solver: str) -> None:
    options = FitOptions(solver=solver, seed=1)
    for n in (1, 2):
        error = _refused(
            lambda n=n: fit(FitGraph(nodes=[_node(dataset=n)]), [_peak()] * n, options),
        )
        assert (error.kind, error.node) == ("dataset_index_out_of_range", "p")


def test_a_batch_and_many_starts_refuse_the_index_for_the_whole_call() -> None:
    graph = FitGraph(nodes=[_node(dataset=1)])
    for call in (
        lambda: fit_batch(graph, [_peak(), _peak()]),
        lambda: fit_multistart(graph, [[1.0, 0.0, 1.0]], _peak()),
    ):
        assert _refused(call).kind == "dataset_index_out_of_range"
    first = fit_batch(FitGraph(nodes=[_node(dataset=0)]), [_peak(), _peak()])
    assert not any(isinstance(row, BatchItemError) for row in first)


@pytest.mark.parametrize("dataset", [None, 0, 3])
def test_the_index_of_a_node_does_not_choose_the_slice_it_acts_on(dataset: int | None) -> None:
    """Each slice is one dataset on its own, whatever index a node of the template has."""
    graph = GlobalFitGraph(
        global_nodes=[_node("g")],
        local_nodes=[constant("c", c=0.0, dataset_index=dataset)],
        n_slices=2,
    )
    plain = GlobalFitGraph(
        global_nodes=[_node("g")],
        local_nodes=[constant("c", c=0.0)],
        n_slices=2,
    )
    data = [_peak(), _peak(0.1)]
    assert graph.fit_all_slices(data) == plain.fit_all_slices(data)


@pytest.mark.parametrize("shared", [None, 0, 1])
@pytest.mark.parametrize("own", [None, 0, 1, 3])
def test_an_index_decides_the_solver_of_auto_in_a_slice(
    shared: int | None,
    own: int | None,
) -> None:
    """A slice with an index somewhere runs ``trf``, one without any runs ``varpro``, bit for bit."""
    graph = GlobalFitGraph(
        global_nodes=[_node("g", dataset=shared)],
        local_nodes=[constant("c", c=0.1, dataset_index=own)],
        n_slices=2,
    )
    data, auto = [_peak(height=3.0), _peak(0.1)], FitOptions(solver="auto")
    first = fit(FitGraph(nodes=graph.global_nodes), data, auto).parameters
    held = _node("g").model_copy(
        update={
            "parameters": {
                name: Parameter(value=first[f"g.{name}"].value, vary=False)
                for name in ("amplitude", "center", "sigma")
            },
        },
    )
    solver = "varpro" if shared is None and own is None else "trf"
    for i, result in enumerate(graph.fit_all_slices(data, auto)):
        alone = FitGraph(nodes=[held, constant(f"c_s{i}", c=0.1)])
        expected = fit(alone, data[i], FitOptions(solver=solver))
        assert result.model_dump_json() == expected.model_dump_json()


def test_a_slice_with_an_index_keeps_its_verdict_with_auto() -> None:
    """``varpro`` leaves the domain of this slice, whose constant is held at that of the other one."""
    graph = GlobalFitGraph(
        global_nodes=[constant("c", c=0.1, dataset_index=1)],
        local_nodes=[_node("g", dataset=1)],
        n_slices=2,
    )
    high = MeasurementData(x=X, y=np.asarray(_peak().y) + 1.0)
    result = graph.fit_all_slices([_peak(), high], FitOptions(solver="auto"))[0]
    assert (result.success, result.message) == (True, "converged_ftol")
    assert result.parameters["g_s0.amplitude"].value == pytest.approx(0.43399, rel=1e-3)


@pytest.mark.parametrize(
    ("options", "shared", "own", "kind"),
    [
        ({"solver": "varpro"}, 1, None, "unsupported_by_solver"),
        ({"jacobian_mode": "chunked"}, None, 1, "chunked_unsupported_scoped"),
    ],
)
def test_a_slice_with_an_index_is_refused_where_an_index_is(
    options: dict[str, Any],
    shared: int | None,
    own: int | None,
    kind: str,
) -> None:
    graph = GlobalFitGraph(
        global_nodes=[_node("g", dataset=shared)],
        local_nodes=[constant("c", c=0.0, dataset_index=own)],
        n_slices=2,
    )
    error = _refused(lambda: graph.fit_all_slices([_peak(), _peak()], FitOptions(**options)))
    assert (error.kind, error.node) == (kind, "c_s0")


def test_a_graph_without_nodes_is_refused_at_the_fit() -> None:
    graph = compose([]).build()
    text, options = graph.model_dump_json(), FitOptions().model_dump_json()
    for call in (
        lambda: fit(graph, _peak()),
        lambda: fit_fast(graph, _peak()),
        lambda: fit_batch(graph, [_peak()]),
        lambda: fit_multistart(graph, np.ones((1, 0)), _peak()),
        lambda: _core.fit(text, _peak().model_dump_json(), options),
    ):
        assert _refused(call).kind == "empty_graph"
    assert [p.kind for p in describe(graph, [9]).problems] == ["empty_graph"]
    assert [p["kind"] for p in json.loads(_core.validate_graph(text))] == ["empty_graph"]


def test_a_graph_without_nodes_can_still_be_built_and_evaluated() -> None:
    graph = FitGraph(nodes=[], derived={"two": "2"})
    assert json.loads(graph.to_canonical_json())["nodes"] == []
    np.testing.assert_array_equal(evaluate(graph, {}, _peak()), np.zeros(X.size))


def test_a_tie_to_a_bare_name_shows_the_form_of_a_reference() -> None:
    nodes = [_node("a"), gaussian("b", amplitude=1.0, center=0.0, sigma=1.0, sigma_expr="sigma")]
    with pytest.raises(ValidationError, match=r"'sigma'.*node\.param, for example 'a\.sigma'"):
        FitGraph(nodes=nodes)


def test_varpro_names_the_node_it_cannot_take() -> None:
    node = true_voigt("v", amplitude=1.0, center=0.0, sigma=1.0, gamma=0.1)
    graph = FitGraph(nodes=[_node(), node])
    error = _refused(lambda: fit(graph, _peak(), FitOptions(solver="varpro")))
    assert (error.kind, error.node) == ("unsupported_by_solver", "v")
    assert "'v'" in str(error)
    assert "true_voigt" in str(error)
    assert "solver='lm'" in str(error)


def test_a_failed_row_has_the_kind_and_its_own_number() -> None:
    graph = FitGraph(nodes=[constant("c", c=2.0)])
    good = MeasurementData(x=[0.0, 1.0], y=[1.0, 2.0])
    bad = MeasurementData(x=[0.0, 1.0, 2.0], y=[1.0, 2.5, 3.0])
    rows = fit_batch(graph, [good, bad, EMPTY, bad], FitOptions(objective="poisson"))
    failed = [row for row in rows if isinstance(row, BatchItemError)]
    assert [(e.index, e.kind) for e in failed] == [
        (1, "not_a_count"),
        (2, "empty_data"),
        (3, "not_a_count"),
    ]
    for error in failed:
        assert f"dataset {error.index}:" in error.message
        assert (error.node, error.param) == (None, None)


def test_a_failed_row_names_the_node_and_the_parameter() -> None:
    node = true_voigt("v", amplitude=1.0, center=0.0, sigma=1.0, gamma=0.1)
    (row,) = fit_batch(FitGraph(nodes=[node]), [_peak()], FitOptions(solver="varpro"))
    assert isinstance(row, BatchItemError)
    assert (row.kind, row.node, row.param) == ("unsupported_by_solver", "v", None)
    (row,) = fit_batch(FitGraph(nodes=[_node()]), [_peak()], FitOptions(solver="nnls"))
    assert isinstance(row, BatchItemError)
    assert (row.kind, row.node, row.param) == ("unsupported_by_solver", "p", "center")


@pytest.mark.parametrize(
    ("limits", "stated"),
    [({"max": 1.5}, "max of 1.5"), ({"min": 1.5}, "min of 1.5")],
    ids=["max", "min"],
)
def test_a_failed_row_names_the_tied_parameter_outside_its_limit(
    limits: dict[str, float],
    stated: str,
) -> None:
    """Of two spectra one ends with the tied width on the allowed side of the limit, the other beyond it."""
    wide = gaussian("wide", amplitude=1.0, center=3.0, sigma=1.0)
    wide.parameters["center"] = Parameter(value=3.0, vary=False)
    wide.parameters["sigma"] = Parameter(value=1.0, expr="p.sigma * 2", **limits)
    graph, options = FitGraph(nodes=[_node(), wide]), FitOptions(solver="lm")
    x = np.linspace(-5.0, 8.0, 131)
    data = [
        MeasurementData(
            x=x,
            y=2.0 * np.exp(-0.5 * (x / s) ** 2) + np.exp(-0.5 * ((x - 3.0) / (2.0 * s)) ** 2),
        )
        for s in (0.6, 0.9)
    ]
    rows = fit_batch(graph, data, options)
    outside = 1 if "max" in limits else 0
    kept, failed = rows[1 - outside], rows[outside]
    assert not isinstance(kept, BatchItemError)
    assert kept.success, kept.message
    assert isinstance(failed, BatchItemError)
    assert (failed.index, failed.kind) == (outside, "unsupported_by_solver")
    assert (failed.node, failed.param) == ("wide", "sigma")
    assert "'wide.sigma' is tied and ends at" in failed.message
    assert f"outside its {stated}" in failed.message
    alone = _refused(lambda: fit(graph, data[outside], options))
    assert (alone.kind, alone.node, alone.param) == (failed.kind, failed.node, failed.param)


def test_a_stored_failed_row_without_the_new_fields_is_read() -> None:
    old = BatchItemError.model_validate_json('{"index": 3, "message": "gone"}')
    assert (old.kind, old.node, old.param) == (None, None, None)
    assert old == BatchItemError(index=3, message="gone")


def test_a_shared_node_of_one_dataset_counts_in_every_slice_of_the_two_stage_fit() -> None:
    """The first stage fits it to its dataset, the second holds it at that value in each slice."""
    graph = GlobalFitGraph(
        global_nodes=[_node("g", dataset=1)],
        local_nodes=[constant("c", c=0.0)],
        n_slices=2,
    )
    data = [_peak(height=3.0), _peak(0.1)]
    first = fit(FitGraph(nodes=graph.global_nodes), data)
    for one, result in zip(data, graph.fit_all_slices(data), strict=True):
        assert result.parameters["g.amplitude"].value == first.parameters["g.amplitude"].value
        curve = result.components["g"]
        np.testing.assert_array_equal(
            curve,
            evaluate(FitGraph(nodes=[_node("g")]), _own(result), one),
        )


def _own(result: Any) -> dict[str, float]:
    """The values of the node ``g`` of ``result``."""
    return {name: p.value for name, p in result.parameters.items() if name.startswith("g.")}
