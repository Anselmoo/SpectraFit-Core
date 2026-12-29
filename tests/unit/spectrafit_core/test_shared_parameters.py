"""Shared parameters of a graph: one parameter, one column, one entry in the result.

The reference is the same model with the sharing written as ties to the first node, which the
engine could fit before. It is checked elsewhere against closed forms and lmfit.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pytest
from hypothesis import given, seed, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from spectrafit_core import (
    ExprEdge,
    FitGraph,
    FitOptions,
    FitResult,
    MeasurementData,
    ModelNodeSpec,
    Parameter,
    _core,
    describe,
    fit,
)
from spectrafit_core.batch import fit_batch
from spectrafit_core.exceptions import SpecError
from spectrafit_core.multistart import fit_multistart

X = np.linspace(-6.0, 6.0, 90)
CENTERS = (-3.1, 0.2, 3.4)
AMPLITUDES = (2.0, 1.0, 1.5)
WIDTH = 0.7


def _data(noise: float = 0.02) -> MeasurementData:
    peaks = zip(AMPLITUDES, CENTERS, strict=True)
    y = sum(a * np.exp(-0.5 * ((X - c) / WIDTH) ** 2) for a, c in peaks)
    y = y + np.random.default_rng(5).normal(0.0, noise, X.size)
    return MeasurementData(x=X.tolist(), y=y.tolist())


def _nodes(**own: Any) -> list[ModelNodeSpec]:
    return [
        ModelNodeSpec(
            id=f"p{i}",
            model_type="gaussian",
            parameters={
                "amplitude": Parameter(value=1.2),
                "center": Parameter(value=round(c)),
                **own.get("parameters", {}),
            },
            shared=own.get("shared", {}),
        )
        for i, c in enumerate(CENTERS)
    ]


def _shared(**width: Any) -> FitGraph:
    width = {"value": 1.0, "min": 0.1, "max": 4.0} | width
    return FitGraph(
        nodes=_nodes(shared={"sigma": "width"}),
        parameters={"width": Parameter(**width)},
    )


def _tied() -> FitGraph:
    sigma = {"sigma": Parameter(value=1.0, min=0.1, max=4.0)}
    ties = [
        ExprEdge(target_node=f"p{i}", target_param="sigma", expression="p0.sigma") for i in (1, 2)
    ]
    return FitGraph(nodes=_nodes(parameters=sigma), expr_edges=ties)


SOLVERS = ["lm", "lm-legacy", "trf", "geodesic", "dogleg", "newton-cg", "irls:huber", "global"]


@pytest.mark.parametrize("solver", SOLVERS)
def test_every_solver_fits_a_shared_parameter_as_the_ties_do(solver: str) -> None:
    options = FitOptions(solver=solver, seed=3 if solver == "global" else None)
    got, want = fit(_shared(), _data(), options), fit(_tied(), _data(), options)
    assert got.success
    assert got.chi2 == want.chi2
    assert got.covariance == want.covariance
    assert got.best_fit == want.best_fit
    assert got.message == want.message
    width, first = got.parameters["width"], want.parameters["p0.sigma"]
    assert (width.value, width.stderr) == (first.value, first.stderr)
    assert (width.min, width.max, width.name) == (0.1, 4.0, "width")
    assert abs(width.value - WIDTH) < 5 * width.stderr
    assert got.covariance_param_order == [
        "width" if key == "p0.sigma" else key for key in want.covariance_param_order
    ]
    assert not any(key.endswith(".sigma") for key in got.parameters)
    assert got.shared_parameters == {"width": ["p0.sigma", "p1.sigma", "p2.sigma"]}
    assert got.derived.keys() == want.derived.keys()
    assert all(got.derived[key] == quantity for key, quantity in want.derived.items())


def test_a_result_with_a_shared_parameter_is_read_back() -> None:
    result = fit(_shared(), _data())
    assert FitResult.model_validate_json(result.model_dump_json()) == result
    alone = fit(_tied(), _data())
    assert "shared_parameters" not in json.loads(alone.model_dump_json())


def test_variable_projection_takes_a_shared_width_and_auto_another_solver() -> None:
    free = _shared(min=-math.inf, max=math.inf)
    projected, joint = (
        fit(free, _data(), FitOptions(solver=solver, tolerance=1e-10))
        for solver in ("varpro", "lm")
    )
    assert projected.success
    assert projected.shared_parameters == joint.shared_parameters
    assert projected.covariance_param_order == joint.covariance_param_order
    for key, p in projected.parameters.items():
        assert p.value == pytest.approx(joint.parameters[key].value, abs=1e-7), key
        assert p.stderr == pytest.approx(joint.parameters[key].stderr, rel=1e-5), key
    assert describe(free, [X.size], options=FitOptions(solver="auto")).solver == "trf"
    assert fit(free, _data(), FitOptions(solver="auto")).success


def test_describe_and_the_fit_name_the_free_parameters_alike() -> None:
    result = fit(_shared(), _data())
    said = describe(_shared(), [X.size])
    assert list(said.free_order or ()) == result.covariance_param_order
    assert said.jacobian_kind == "analytic"
    assert said.dof == result.dof


def test_the_bound_and_its_warning_have_the_shared_name() -> None:
    result = fit(_shared(value=1.5, min=1.2), _data())
    assert result.parameters["width"].at_bound == "lower"
    (warning,) = [w for w in result.warnings if w.kind == "parameter_at_bound"]
    assert warning.parameters == ("width",)
    assert "width" in warning.message
    assert ".sigma" not in warning.message


def test_a_fixed_and_a_tied_shared_parameter() -> None:
    held = fit(_shared(value=0.7, vary=False), _data())
    assert held.parameters["width"].value == 0.7
    assert held.covariance_param_order is not None
    assert len(held.covariance_param_order) == 6
    tied = _shared(expr="p0.amplitude / 3")
    result = fit(tied, _data())
    assert result.parameters["width"].value == pytest.approx(
        result.parameters["p0.amplitude"].value / 3,
        rel=1e-15,
    )
    assert result.parameters["width"].stderr == pytest.approx(
        result.parameters["p0.amplitude"].stderr / 3,
        rel=1e-12,
    )


def test_an_expression_reaches_a_shared_parameter_through_a_node() -> None:
    graph = _shared()
    graph = graph.model_copy(update={"derived": {"twice": "2 * p1.sigma"}})
    result = fit(graph, _data())
    width = result.parameters["width"]
    assert result.derived["twice"].value == 2 * width.value
    assert result.derived["twice"].stderr == pytest.approx(2 * width.stderr, rel=1e-12)


def test_an_evaluation_takes_the_shared_name() -> None:
    values = {"width": 0.5}
    for i, (a, c) in enumerate(zip(AMPLITUDES, CENTERS, strict=True)):
        values |= {f"p{i}.amplitude": a, f"p{i}.center": c}
    parts = _shared().eval_components(values, _data())
    for i, (a, c) in enumerate(zip(AMPLITUDES, CENTERS, strict=True)):
        want = a * np.exp(-0.5 * ((X - c) / 0.5) ** 2)
        np.testing.assert_allclose(parts[f"p{i}"], want, rtol=1e-13, atol=1e-300)
    total = _shared().eval(values, _data())
    np.testing.assert_allclose(total, sum(parts.values()), rtol=1e-14)


def test_an_evaluation_without_the_shared_value_names_it() -> None:
    values = {f"p{i}.{name}": 1.0 for i in range(3) for name in ("amplitude", "center")}
    for evaluate in (_shared().eval, _shared().eval_components):
        with pytest.raises(ValueError, match="missing parameter key 'width'"):
            evaluate(values, _data())


def test_starts_and_batches_know_the_shared_name() -> None:
    single = fit(_shared(), _data())
    order = single.covariance_param_order
    assert order is not None
    start = [_start(key) for key in order]
    outcome = fit_multistart(_shared(), [start], _data())
    assert list(outcome.free_keys) == order
    assert outcome.rows[0].parameters == single.parameters
    (item,) = fit_batch(_shared(), [_data()])
    assert item.parameters == single.parameters


def _start(key: str) -> float:
    if key == "width":
        return 1.0
    node, name = key.split(".")
    return 1.2 if name == "amplitude" else float(round(CENTERS[int(node[1:])]))


REFUSED: dict[str, tuple[dict[str, Any], str]] = {
    "unknown": (
        {"nodes": [*_nodes(shared={"sigma": "width"})[:2], *_nodes(shared={"sigma": "wdth"})[2:]]},
        "'wdth'",
    ),
    "unused": (
        {"parameters": {"width": Parameter(value=1.0), "spare": Parameter(value=1.0)}},
        "no node uses the shared parameter 'spare'",
    ),
    "tied at one place": (
        {"expr_edges": [ExprEdge(target_node="p1", target_param="sigma", expression="p0.center")]},
        "tie it with the expr of 'width'",
    ),
    "tied to itself": (
        {"parameters": {"width": Parameter(value=1.0, expr="2 * p2.sigma")}},
        "cycle",
    ),
    "name with a dot": (
        {"parameters": {"p0.sigma": Parameter(value=1.0)}},
        "invalid identifier 'p0.sigma'",
    ),
    "value of its own": (
        {"nodes": _nodes(shared={"sigma": "width"}, parameters={"sigma": Parameter(value=1.0)})},
        "has a value of its own too",
    ),
    "unknown name in the model": (
        {"nodes": _nodes(shared={"sigma": "width", "gamma": "width"})},
        "unknown parameter 'p0.gamma'",
    ),
}


@pytest.mark.parametrize("case", REFUSED)
def test_a_wrong_use_is_refused_at_construction(case: str) -> None:
    change, message = REFUSED[case]
    graph = _shared()
    fields: dict[str, Any] = {"nodes": graph.nodes, "parameters": graph.parameters} | change
    with pytest.raises(ValidationError, match=message):
        FitGraph(**fields)


def test_a_graph_states_the_version_of_what_it_uses() -> None:
    assert _shared().schema_version == "0.2"
    plain = _tied()
    written = plain.model_dump(mode="json")
    assert written["schema_version"] == "0.1"
    assert "parameters" not in written
    assert all("shared" not in node for node in written["nodes"])
    plain.parameters = {"width": Parameter(value=1.0)}
    assert plain.model_dump()["schema_version"] == "0.2"


# --- the canonical form ----------------------------------------------------------------

_names = st.from_regex(r"[A-Za-z_][A-Za-z0-9_]{0,6}", fullmatch=True)
_numbers = st.floats(allow_nan=False, allow_infinity=False)


@st.composite
def _parameters(draw: st.DrawFn) -> dict[str, Any]:
    low, high = sorted((draw(_numbers), draw(_numbers)))
    return {
        "value": draw(_numbers),
        "min": draw(st.sampled_from([None, low])),
        "max": draw(st.sampled_from([None, high])),
        "vary": draw(st.booleans()),
        "scale": draw(st.none() | st.floats(min_value=1e-300, max_value=1e300)),
    }


@st.composite
def _graphs(draw: st.DrawFn) -> dict[str, Any]:
    ids = draw(st.lists(_names, min_size=1, max_size=6, unique=True))
    shared = draw(st.lists(_names, max_size=2, unique=True))
    kinds = {"gaussian": ("amplitude", "center", "sigma"), "linear": ("slope", "intercept")}
    nodes, edges, used = [], [], set()
    for i, node_id in enumerate(ids):
        kind = draw(st.sampled_from(sorted(kinds)))
        node = {"id": node_id, "model_type": kind, "parameters": {}, "shared": {}}
        for name in kinds[kind]:
            if shared and draw(st.booleans()):
                node["shared"][name] = draw(st.sampled_from(shared))
                used.add(node["shared"][name])
                continue
            node["parameters"][name] = draw(_parameters())
            if i and draw(st.booleans()):
                # To an earlier node, so that no cycle can arise.
                source = f"{ids[0]}.{kinds[nodes[0]['model_type']][0]}"
                edges.append(
                    {"target_node": node_id, "target_param": name, "expression": f"2 * {source}"},
                )
        if draw(st.booleans()):
            node["dataset_index"] = draw(st.integers(0, 3))
        nodes.append(node)
    return {
        "schema_version": draw(st.sampled_from(["0.1", "0.2"])),
        "nodes": nodes,
        "expr_edges": edges,
        "derived": dict.fromkeys(draw(st.lists(_names, max_size=2, unique=True)), "1.5"),
        "parameters": {name: draw(_parameters()) for name in sorted(used)},
    }


@seed(20)
@settings(max_examples=50, deadline=None, database=None)
@given(graph=_graphs(), order=st.randoms(use_true_random=False))
def test_the_canonical_text_is_stable_and_free_of_order(graph: dict[str, Any], order: Any) -> None:
    text = _core.canonicalize(json.dumps(graph))
    assert _core.canonicalize(text) == text

    def mixed(value: Any) -> Any:
        """``value`` with the keys of every object, the nodes and the ties in another order."""
        if isinstance(value, dict):
            keys = list(value)
            order.shuffle(keys)
            return {key: mixed(value[key]) for key in keys}
        if isinstance(value, list):
            items = [mixed(item) for item in value]
            order.shuffle(items)
            return items
        return value

    assert _core.canonicalize(json.dumps(mixed(graph))) == text
    read = json.loads(text)
    assert [n["id"] for n in read["nodes"]] == sorted(n["id"] for n in graph["nodes"])
    for node in graph["nodes"]:
        (same,) = [n for n in read["nodes"] if n["id"] == node["id"]]
        assert {k: p["value"] for k, p in same["parameters"].items()} == {
            k: p["value"] for k, p in node["parameters"].items()
        }


def test_the_canonical_text_of_a_graph_object() -> None:
    graph = _shared()
    other = FitGraph(nodes=graph.nodes[::-1], parameters=graph.parameters)
    text = graph.to_canonical_json()
    assert other.to_canonical_json() == text
    assert FitGraph.model_validate_json(text).to_canonical_json() == text
    assert graph != other
    wider = _shared(value=1.0 + 2**-52)
    assert wider.to_canonical_json() != text
    lacking = FitGraph(nodes=[ModelNodeSpec(id="p", model_type="gaussian", parameters={})])
    with pytest.raises(SpecError, match="missing required parameter"):
        lacking.to_canonical_json()
