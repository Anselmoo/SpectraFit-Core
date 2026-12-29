"""Wrong names and values are refused with a message that says what to change, and options keep their identity."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError
from spectrafit_core import (
    Budget,
    FitGraph,
    FitOptions,
    GlobalFitGraph,
    MeasurementData,
    ParseError,
    SpecError,
    _core,
    constant,
    evaluate,
    evaluate_components,
    fit,
    fit_fast,
    gaussian,
)
from spectrafit_core.baselines import Arpls, baseline

X = np.linspace(-4.0, 4.0, 41)
NEWER: list[dict[str, Any]] = [
    {"budget": Budget(max_nfev=100)},
    {"ridge": 0.5},
    {"return_leverage": True},
    {"return_jacobian": True},
    {"jacobian_mode": "chunked"},
    {"objective": "poisson"},
    {"de_update": "generational"},
    {"de_init": [[1.0, 2.0]] * 4},
    {"de_refine_top_k": 2},
]


def _peak(center: float = 0.0, height: float = 2.0) -> MeasurementData:
    noise = 0.01 * np.cos(17.0 * X)
    return MeasurementData(x=X, y=height * np.exp(-0.5 * (X - center) ** 2) + noise)


def _node(name: str = "p", dataset: int | None = None, center: float = 0.1) -> Any:
    return gaussian(name, amplitude=1.5, center=center, sigma=1.1, dataset_index=dataset)


def _refused(call: Callable[[], object]) -> SpecError:
    with pytest.raises(SpecError) as caught:
        call()
    return caught.value


def _shared(names: Any, nodes: list[Any] | None = None) -> GlobalFitGraph:
    local = [_node("pk"), constant("bg", c=0.0)] if nodes is None else nodes
    return GlobalFitGraph(global_nodes=[], local_nodes=local, n_slices=2, shared_local_params=names)


@pytest.mark.parametrize(
    ("names", "wrong"),
    [
        (["sgima"], "sgima"),
        (["sigma", "sgima"], "sgima"),
        ({"peak": ["sigma"]}, "peak"),
        ({"peak": []}, "peak"),
        ({"pk": ["sgima"]}, "sgima"),
        ({"bg": ["sigma"]}, "sigma"),
    ],
)
def test_a_shared_name_that_matches_nothing_is_refused(names: Any, wrong: str) -> None:
    with pytest.raises(ValidationError, match=f"shared_local_params.*'{wrong}'"):
        _shared(names)


def test_a_shared_name_without_any_local_node_is_refused() -> None:
    with pytest.raises(ValidationError, match=r"shared_local_params.*'sigma'"):
        _shared(["sigma"], nodes=[])


@pytest.mark.parametrize("names", [[], {}, ["sigma"], ["c", "sigma"], {"pk": ["sigma"], "bg": []}])
def test_a_shared_name_of_some_local_node_is_accepted(names: Any) -> None:
    flat = _shared(names).to_fit_graph()
    asked = {name for name in ("sigma", "c") if name in str(names)}
    assert {key.split("_")[1] for key in flat.parameters} == asked


def test_a_global_graph_passes_the_threads_on(monkeypatch: pytest.MonkeyPatch) -> None:
    graph = GlobalFitGraph(
        global_nodes=[_node("g")],
        local_nodes=[constant("c", c=0.0)],
        n_slices=2,
    )
    data = [_peak(), _peak(0.1)]
    joint, slices = graph.fit(data), graph.fit_all_slices(data)
    seen: list[int | None] = []
    engine = _core.fit_arrays

    def recorded(*args: Any, threads: int | None = None, **kwargs: Any) -> str:
        seen.append(threads)
        return engine(*args, threads=threads, **kwargs)

    monkeypatch.setattr(_core, "fit_arrays", recorded)
    assert graph.fit(data, threads=2) == joint
    assert graph.fit_all_slices(data, threads=1) == slices
    assert seen == [2, 1, 1, 1]
    for call in (graph.fit, graph.fit_all_slices):
        assert _refused(lambda call=call: call(data, threads=0)).kind == "invalid_option"


def test_data_given_as_arrays_name_the_model_for_them() -> None:
    graph = FitGraph(nodes=[_node()])
    several = GlobalFitGraph(global_nodes=[_node()], local_nodes=[], n_slices=1)
    for call in (
        lambda: fit(graph, X, X),
        lambda: fit(graph, [1.0, 2.0], [3.0, 4.0]),
        lambda: fit_fast(graph, X, X),
        lambda: several.fit([_peak()], X),
        lambda: several.fit_all_slices([_peak()], X),
    ):
        assert "MeasurementData(x=..., y=...)" in str(_refused(call))
    assert fit(graph, _peak(), {}).success


def test_a_tie_without_a_value_says_that_it_needs_one() -> None:
    with pytest.raises(
        TypeError,
        match=r"missing required parameter 'sigma'.*start value.*sigma_expr",
    ):
        gaussian("b", amplitude=1.0, center=0.0, sigma_expr="a.sigma")
    with pytest.raises(TypeError, match=r"missing required parameter 'sigma'$"):
        gaussian("b", amplitude=1.0, center=0.0)


def test_a_baseline_by_name_lists_the_settings() -> None:
    spec: Any = "arpls"
    assert "Arpls()" in str(_refused(lambda: baseline(X, spec)))
    assert baseline(X, Arpls()).values.shape == X.shape


def test_a_repeated_node_id_is_named() -> None:
    with pytest.raises(ValidationError, match=r"node ids must be unique.*'twice'"):
        FitGraph(nodes=[_node("once"), _node("twice"), _node("twice")])


@pytest.mark.parametrize("field", ["x", "y", "sigma"])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("at", [0, 5, 40])
def test_a_value_that_is_not_finite_is_named_by_its_index(field: str, bad: float, at: int) -> None:
    arrays = {"x": X.copy(), "y": X.copy(), "sigma": np.ones(X.size)}
    arrays[field][at] = bad
    with pytest.raises(ValidationError, match=rf"finite.*index {at}\b"):
        MeasurementData(**arrays)


def test_a_coordinate_that_is_not_finite_is_named_by_its_point() -> None:
    x = np.zeros((4, 2))
    x[2, 1] = np.nan
    with pytest.raises(ValidationError, match=r"finite.*index 2\b"):
        MeasurementData(x=x, y=np.zeros(4))


@pytest.mark.parametrize("x", [np.nan, np.inf, -np.inf, 1.0, np.full((1, 1, 1), np.nan)])
def test_coordinates_of_a_wrong_shape_are_refused_for_their_shape(x: Any) -> None:
    """A single number has no index, so its shape is checked before its value."""
    with pytest.raises(ValidationError, match=r"x must have shape \(N,\) or \(N, D\)"):
        MeasurementData(x=x, y=[1.0])


def test_the_parameters_of_a_result_are_values() -> None:
    graph = FitGraph(nodes=[_node()])
    result = fit(graph, _peak())
    values = {name: p.value for name, p in result.parameters.items()}
    curve = evaluate(graph, values, _peak())
    np.testing.assert_array_equal(evaluate(graph, result.parameters, _peak()), curve)
    np.testing.assert_array_equal(graph.eval(result.parameters, _peak()), curve)
    for call in (evaluate_components, FitGraph.eval_components):
        np.testing.assert_array_equal(call(graph, result.parameters, _peak())["p"], curve)


@pytest.mark.parametrize(
    "bad",
    [float("nan"), float("inf"), 10**400, "1", None, True, {"value": 1.0}, [1.0]],
)
def test_a_wrong_value_of_an_evaluation_is_named(bad: object) -> None:
    values = {"p.amplitude": 1.0, "p.center": bad, "p.sigma": 1.0}
    with pytest.raises(ParseError, match=r"'p\.center'") as caught:
        evaluate(FitGraph(nodes=[_node()]), values, _peak())
    assert caught.value.kind == "parse"


def test_numbers_of_every_type_are_values() -> None:
    graph = FitGraph(nodes=[_node()])
    plain = evaluate(graph, {"p.amplitude": 1.0, "p.center": 0.0, "p.sigma": 2.0}, _peak())
    mixed = {"p.amplitude": np.float64(1.0), "p.center": np.int64(0), "p.sigma": 2}
    np.testing.assert_array_equal(evaluate(graph, mixed, _peak()), plain)


def test_the_text_of_a_failed_fit_says_what_to_change() -> None:
    graph = FitGraph(nodes=[_node(center=1.5)])
    spent = fit(graph, _peak(), FitOptions(budget=Budget(max_nfev=2)))
    assert (spent.termination, spent.message.split(";")[0]) == (
        "budget_exhausted",
        "max_iterations",
    )
    assert "budget" in spent.explain()
    broken = fit(FitGraph(nodes=[gaussian("p", amplitude=1.0, center=0.0, sigma=0.0)]), _peak())
    assert broken.message == "numerical_error"
    assert "start values" in broken.explain()


@pytest.mark.parametrize("given", [{}, {"solver": "trf"}, {"schema_version": "0.2"}, *NEWER])
def test_options_equal_themselves_after_a_round_trip(given: dict[str, Any]) -> None:
    options = FitOptions(**given)
    text = options.model_dump_json()
    read = FitOptions.model_validate_json(text)
    assert read == options
    assert options == read
    assert read.model_dump_json() == text
    assert options.schema_version == given.get("schema_version", "0.1")


def test_options_that_differ_are_not_equal() -> None:
    options = [FitOptions(), FitOptions(solver="trf"), *(FitOptions(**given) for given in NEWER)]
    for i, one in enumerate(options):
        assert [one == other for other in options] == [i == j for j in range(len(options))]
    assert FitOptions() != FitOptions(schema_version="0.2")
    assert FitOptions() != object()


def test_a_field_taken_away_again_leaves_the_json_as_it_was() -> None:
    changed = FitOptions(budget=Budget(max_nfev=9)).model_copy(update={"budget": None})
    assert changed.model_dump_json() == FitOptions().model_dump_json()
