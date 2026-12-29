"""The curve of one dataset of a graph whose nodes belong to different datasets."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from spectrafit_core import (
    FitGraph,
    GlobalFitGraph,
    MeasurementData,
    SpecError,
    _core,
    constant,
    evaluate,
    evaluate_components,
    fit,
    gaussian,
    linear,
)

X = np.linspace(-4.0, 4.0, 41)


def _peak(center: float = 0.0, height: float = 2.0) -> MeasurementData:
    noise = 0.01 * np.cos(17.0 * X)
    return MeasurementData(x=X, y=height * np.exp(-0.5 * (X - center) ** 2) + noise)


def _node(name: str = "p", dataset: int | None = None, center: float = 0.1) -> Any:
    return gaussian(name, amplitude=1.5, center=center, sigma=1.1, dataset_index=dataset)


def _refused(call: Callable[[], object]) -> SpecError:
    with pytest.raises(SpecError) as caught:
        call()
    return caught.value


def _joint() -> tuple[FitGraph, list[MeasurementData]]:
    nodes = [constant("bg", c=0.1), _node("a", 0, 0.2), _node("b", 1, 1.8)]
    return FitGraph(nodes=nodes), [_peak(0.0), _peak(2.0, 5.0)]


def test_the_curve_of_a_joint_graph_needs_the_dataset() -> None:
    graph, data = _joint()
    result = fit(graph, data)
    assert result.dataset_slices is not None
    values = {name: p.value for name, p in result.parameters.items()}
    for d, piece in enumerate(result.dataset_slices):
        curve = evaluate(graph, values, data[d], dataset=d)
        np.testing.assert_allclose(curve, piece.best_fit, rtol=1e-14, atol=1e-15)
        np.testing.assert_array_equal(graph.eval(values, data[d], dataset=d), curve)
        parts = evaluate_components(graph, values, data[d], dataset=d)
        method = graph.eval_components(values, data[d], dataset=d)
        assert parts.keys() == method.keys() == {"a", "b", "bg"}
        for name, part in parts.items():
            np.testing.assert_array_equal(method[name], part)
        assert not parts["ba"[d]].any()
        np.testing.assert_allclose(sum(parts.values()), curve, rtol=1e-14)


def test_a_joint_graph_without_the_dataset_is_refused() -> None:
    graph, data = _joint()
    values = json.dumps(
        {f"{n.id}.{k}": p.value for n in graph.nodes for k, p in n.parameters.items()},
    )
    named = json.loads(values)
    text, points = graph.model_dump_json(), data[0].model_dump_json()
    for call in (
        lambda: evaluate(graph, named, data[0]),
        lambda: evaluate_components(graph, named, data[0]),
        lambda: graph.eval(named, data[0]),
        lambda: graph.eval_components(named, data[0]),
        lambda: _core.evaluate(text, values, points),
        lambda: _core.evaluate_components(text, values, points),
    ):
        error = _refused(call)
        assert (error.kind, error.node) == ("invalid_option", "a")
        assert "dataset" in str(error)


def test_a_dataset_below_zero_is_refused_and_one_without_nodes_of_its_own_is_not() -> None:
    graph, data = _joint()
    values = {f"{n.id}.{k}": p.value for n in graph.nodes for k, p in n.parameters.items()}
    error = _refused(lambda: evaluate(graph, values, data[0], dataset=-1))
    assert error.kind == "dataset_index_out_of_range"
    for d in (2, 7, 2**63 - 1):
        np.testing.assert_array_equal(
            evaluate(graph, values, data[0], dataset=d),
            np.full(X.size, 0.1),
        )


@settings(max_examples=40, deadline=None)
@given(
    scopes=st.lists(st.none() | st.integers(0, 3), min_size=1, max_size=4),
    dataset=st.integers(0, 4),
)
def test_the_curve_of_a_dataset_is_that_of_its_nodes(
    scopes: list[int | None],
    dataset: int,
) -> None:
    """The same bits as the graph from which the nodes of the other datasets were taken out."""
    nodes = [_node(f"n{i}", scope, 0.3 * i) for i, scope in enumerate(scopes)]
    values = {f"{n.id}.{k}": p.value for n in nodes for k, p in n.parameters.items()}
    own = [
        n.model_copy(update={"dataset_index": None})
        for n in nodes
        if n.dataset_index in (None, dataset)
    ]
    got = evaluate(FitGraph(nodes=nodes), values, _peak(), dataset=dataset)
    np.testing.assert_array_equal(got, evaluate(FitGraph(nodes=own), values, _peak()))


def test_without_nodes_of_one_dataset_the_argument_changes_no_bit() -> None:
    graph = FitGraph(nodes=[_node(), linear("l", slope=0.1, intercept=0.3)])
    values = {f"{n.id}.{k}": p.value for n in graph.nodes for k, p in n.parameters.items()}
    plain = evaluate(graph, values, _peak())
    for d in (0, 5):
        np.testing.assert_array_equal(evaluate(graph, values, _peak(), dataset=d), plain)


def test_the_parameters_of_a_joint_result_give_its_curves() -> None:
    """With a parameter shared by all slices, which the result holds under a name of its own."""
    graph = GlobalFitGraph(
        global_nodes=[],
        local_nodes=[_node("pk")],
        n_slices=2,
        shared_local_params=["sigma"],
    )
    data = [_peak(0.0), _peak(0.3, 5.0)]
    result = graph.fit(data)
    assert result.dataset_slices is not None
    for d, piece in enumerate(result.dataset_slices):
        curve = evaluate(graph.to_fit_graph(), result.parameters, data[d], dataset=d)
        np.testing.assert_allclose(curve, piece.best_fit, rtol=1e-14, atol=1e-15)
