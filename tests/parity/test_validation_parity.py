"""Python and the engine accept and refuse the same graphs.

Each graph is given as JSON. ``FitGraph`` must refuse it at construction
exactly when ``_core.fit`` refuses the raw JSON. The engine's error has a kind,
a node and a parameter; the message of ``FitGraph`` names the same node and
parameter in its own words.

Two refusals are the engine's alone, when a fit is asked for: a missing
parameter and a model constant that is free or tied.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from spectrafit_core import (
    FitGraph,
    FitOptions,
    MeasurementData,
    ModelType,
    SpecError,
    _core,
    evaluate,
)
from spectrafit_core.compose import CANONICAL_PARAMS

Json = dict[str, Any]

X = np.linspace(-6.0, 6.0, 81)
TRUTH = {"a": (2.0, -1.5, 0.8), "b": (1.0, 1.5, 0.8)}
START = {"a": (1.6, -1.3, 1.0), "b": (0.8, 1.4, 1.0)}
NAMES = ("amplitude", "center", "sigma")


def _curve() -> np.ndarray:
    """The sum of the two Gaussians of ``TRUTH`` on ``X``.

    Returns:
        The curve.
    """
    peaks = [a * np.exp(-0.5 * ((X - c) / s) ** 2) for a, c, s in TRUTH.values()]
    return np.sum(peaks, axis=0)


def _graph(**changes: Json) -> Json:
    """Gaussians ``a`` and ``b``, with ``node__param`` fields updated by ``changes``.

    Returns:
        The graph as a JSON object.
    """
    nodes = [
        {
            "id": node,
            "model_type": "gaussian",
            "parameters": {
                name: {"value": value, "min": None, "max": None, "vary": True}
                for name, value in zip(NAMES, values, strict=True)
            },
        }
        for node, values in START.items()
    ]
    for key, fields in changes.items():
        node, param = key.split("__")
        parameters = nodes[list(START).index(node)]["parameters"]
        parameters.setdefault(param, {"value": 1.0, "min": None, "max": None, "vary": True})
        parameters[param].update(fields)
    return {"schema_version": "0.1", "nodes": nodes, "expr_edges": []}


def _tied(*ties: tuple[str, str]) -> Json:
    """``_graph`` with the ties ``(target, expression)``.

    Returns:
        The graph as a JSON object.
    """
    graph = _graph()
    for target, expression in ties:
        node, param = target.split(".")
        graph["expr_edges"].append(
            {"target_node": node, "target_param": param, "expression": expression},
        )
    return graph


def _fit(graph: Json) -> Json:
    """Fit the raw JSON with the engine.

    Returns:
        The decoded result.
    """
    data = json.dumps({"x": [[v] for v in X.tolist()], "y": _curve().tolist()})
    return json.loads(
        _core.fit(json.dumps(graph), data, FitOptions(solver="trf").model_dump_json()),
    )


REFUSED: dict[str, tuple[Json, tuple[str, str, str]]] = {
    "unknown-parameter": (_graph(a__bogus={}), ("unknown_parameter", "a", "bogus")),
    "reference-to-unknown-parameter": (
        _tied(("b.sigma", "a.width")),
        ("unknown_tie_reference", "a", "width"),
    ),
    "reference-to-unknown-node": (
        _tied(("b.sigma", "ghost.sigma")),
        ("unknown_tie_reference", "ghost", "sigma"),
    ),
    "reference-with-blanks-around-the-dot": (
        _tied(("b.sigma", "ghost . sigma")),
        ("unknown_tie_reference", "ghost", "sigma"),
    ),
    "parameter-expr-to-unknown-parameter": (
        _graph(b__sigma={"expr": "a.width"}),
        ("unknown_tie_reference", "a", "width"),
    ),
    "target-on-unknown-node": (
        _tied(("ghost.sigma", "a.sigma")),
        ("unknown_tie_target", "ghost", "sigma"),
    ),
    "target-on-unknown-parameter": (
        _tied(("b.width", "a.sigma")),
        ("unknown_tie_target", "b", "width"),
    ),
    "crossed-bounds": (
        _graph(a__center={"value": 1.5, "min": 2.0, "max": 1.0}),
        ("invalid_bounds", "a", "center"),
    ),
    "scale-negative": (_graph(a__sigma={"scale": -1.0}), ("invalid_scale", "a", "sigma")),
    "scale-zero": (_graph(a__sigma={"scale": 0.0}), ("invalid_scale", "a", "sigma")),
    "two-ties-on-one-parameter": (
        _tied(("b.sigma", "a.sigma"), ("b.sigma", "a.sigma")),
        ("duplicate_expr_target", "b", "sigma"),
    ),
    "expression-nested-too-deeply": (
        _tied(("b.sigma", "-" * 100_000 + "a.sigma")),
        ("invalid_expression", "b", "sigma"),
    ),
    "expression-too-long": (
        _tied(("b.sigma", "+".join(["a.sigma"] * 100_000))),
        ("invalid_expression", "b", "sigma"),
    ),
    "number-too-large": (_tied(("b.sigma", "1e999")), ("invalid_expression", "b", "sigma")),
    "expression-does-not-parse": (
        _tied(("b.sigma", "a.sigma +")),
        ("invalid_expression", "b", "sigma"),
    ),
}


def _python_refusals(graph: Json) -> list[str]:
    """The messages with which ``FitGraph`` refuses ``graph``.

    Returns:
        One message per problem found.
    """
    with pytest.raises(ValidationError) as info:
        FitGraph.model_validate(graph)
    return [error["msg"] for error in info.value.errors()]


def _engine_refusal(graph: Json) -> tuple[str, str | None, str | None]:
    """The refusal of ``graph`` by the engine.

    Returns:
        The kind, the node and the parameter.
    """
    with pytest.raises(SpecError) as info:
        _fit(graph)
    return info.value.kind, info.value.node, info.value.param


@pytest.mark.parametrize("case", REFUSED)
def test_engine_refuses(case: str) -> None:
    graph, expected = REFUSED[case]
    assert _engine_refusal(graph) == expected


@pytest.mark.parametrize("case", REFUSED)
def test_python_refuses(case: str) -> None:
    graph, (_, node, param) = REFUSED[case]
    (message,) = _python_refusals(graph)
    assert f"'{node}.{param}'" in message


def test_engine_refuses_a_missing_parameter() -> None:
    """``FitGraph`` leaves this one to the engine, whose error is typed."""
    graph = _graph()
    del graph["nodes"][0]["parameters"]["sigma"]
    FitGraph.model_validate(graph)
    assert _engine_refusal(graph) == ("missing_parameter", "a", "sigma")


@pytest.mark.parametrize("constant", [{"vary": True}, {"vary": False, "expr": "p.c0 * 0.5"}])
def test_engine_refuses_to_fit_a_free_or_tied_model_constant(constant: Json) -> None:
    """``FitGraph`` accepts it, because the graph can be evaluated."""
    graph = _graph()
    values = {"c0": 1.0, "c1": 2.0, "c2": 3.0, "x0": 0.5}
    parameters = {
        n: {"value": v, "min": None, "max": None, "vary": True} for n, v in values.items()
    }
    parameters["x0"].update(constant)
    graph["nodes"] = [{"id": "p", "model_type": "polynomial2", "parameters": parameters}]
    params = {f"p.{name}": value for name, value in values.items()}
    curve = evaluate(FitGraph.model_validate(graph), params, MeasurementData(x=[1.5], y=[0.0]))
    assert curve.tolist() == [1.0 + 2.0 + 3.0]
    assert _engine_refusal(graph) == ("invalid_option", "p", "x0")


def _nd_graph(*names: str) -> Json:
    """One ``gaussian_nd`` node ``p`` with the parameters ``names``.

    Returns:
        The graph as a JSON object.
    """
    parameters = {n: {"value": 1.0, "min": None, "max": None, "vary": True} for n in names}
    node = {"id": "p", "model_type": "gaussian_nd", "parameters": parameters}
    return {"schema_version": "0.1", "nodes": [node], "expr_edges": []}


@pytest.mark.parametrize("n_dims", [1, 2, 3, 11])
def test_the_parameters_of_an_nd_peak_depend_on_its_dimension(n_dims: int) -> None:
    """``sigma_<d>`` is unknown to a peak with the axes ``0 .. d - 1``, and known with one more."""
    axes = [f"{kind}_{i}" for kind in ("center", "sigma") for i in range(n_dims)]
    FitGraph.model_validate(_nd_graph("amplitude", *axes))
    beyond = f"sigma_{n_dims}"
    graph = _nd_graph("amplitude", *axes, beyond)
    (message,) = _python_refusals(graph)
    assert f"'p.{beyond}'" in message
    assert _engine_refusal(graph) == ("unknown_parameter", "p", beyond)
    FitGraph.model_validate(_nd_graph("amplitude", *axes, beyond, f"center_{n_dims}"))


def test_an_nd_peak_without_a_center_lacks_the_first_one() -> None:
    """It has one axis then, so its ``sigma_0`` is known and the engine misses ``center_0``."""
    graph = _nd_graph("amplitude", "sigma_0")
    FitGraph.model_validate(graph)
    assert _engine_refusal(graph) == ("missing_parameter", "p", "center_0")


@pytest.mark.parametrize("model_type", json.loads(_core.model_type_wire_strings()))
def test_both_sides_know_the_same_parameters_of_every_model(model_type: str) -> None:
    """Both refuse one parameter too many and list the same names, in the same order."""
    variable = {
        "gaussian_nd": ("amplitude", "center_0", "sigma_0"),
        "chebyshev": ("c0", "c1", "x_min", "x_max"),
        "bspline": ("c0", "c1", "c2", "c3", "t0", "t1"),
        "kinetic_ode": ("amplitude_0", "k_0_0_to", "population_0", "center", "rtol", "atol"),
        "kinetic_species": ("amplitude_0", "k_0", "population_0", "center", "sigma"),
    }
    names = variable.get(model_type) or CANONICAL_PARAMS[ModelType(model_type)]
    graph = _nd_graph(*names, "bogus")
    graph["nodes"][0]["model_type"] = model_type
    if model_type == "reference":
        graph["nodes"][0]["table"] = {"x": [0.0, 1.0], "y": [0.0, 1.0]}
    parameters = graph["nodes"][0]["parameters"]
    for constant in ("x0", "x_min", "x_max", "y_min", "y_max", "t0", "t1", "rtol", "atol"):
        parameters.get(constant, {}).update(vary=False)
    listed = (
        f"the model '{model_type}' has {', '.join(names)}; "
        "a constant for a tie belongs in its expression"
    )
    (message,) = _python_refusals(graph)
    assert message.endswith(listed)
    with pytest.raises(SpecError) as info:
        _fit(graph)
    assert str(info.value).endswith(listed)


CYCLES = {
    "three": (
        _tied(("a.sigma", "b.sigma"), ("b.sigma", "a.center"), ("a.center", "a.sigma")),
        ["a.sigma", "b.sigma", "a.center", "a.sigma"],
    ),
    "self": (_tied(("a.sigma", "a.sigma")), ["a.sigma", "a.sigma"]),
    "entered-from-outside": (
        _tied(("a.center", "a.sigma"), ("a.sigma", "b.sigma"), ("b.sigma", "a.sigma")),
        ["a.sigma", "b.sigma", "a.sigma"],
    ),
}


@pytest.mark.parametrize("case", CYCLES)
def test_engine_refuses_a_cycle_with_its_path(case: str) -> None:
    graph, path = CYCLES[case]
    with pytest.raises(SpecError) as info:
        _fit(graph)
    assert info.value.kind == "cycle"
    assert f"{info.value.node}.{info.value.param}" == path[0] == path[-1]
    assert str(info.value).rsplit(": ", 1)[1].split(" -> ") == path


@pytest.mark.parametrize("case", CYCLES)
def test_python_refuses_a_cycle_with_the_same_path(case: str) -> None:
    graph, path = CYCLES[case]
    (message,) = _python_refusals(graph)
    assert message.rsplit(": ", 1)[1].split(" -> ") == path


@pytest.mark.parametrize("field", ["value", "scale"])
@pytest.mark.parametrize("number", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_numbers_are_refused(field: str, number: float) -> None:
    """JSON has no NaN or infinity: the engine's parser refuses them before its rules."""
    graph = _graph(a__sigma={field: number})
    (message,) = _python_refusals(graph)
    assert field in message
    assert "'a.sigma'" in message
    assert _engine_refusal(graph) == ("parse", None, None)


def test_a_non_finite_start_row_is_refused() -> None:
    """The one route on which a non-finite value reaches the engine's rules."""
    starts = np.array([[1.6, -1.3, np.nan, 0.8, 1.4, 1.0]])
    options = FitOptions(solver="trf").model_dump_json()
    raw = _core.fit_multistart_arrays(
        json.dumps(_graph()),
        starts,
        X,
        _curve(),
        None,
        [X.size],
        1,
        options,
    )
    assert "the value of 'a.sigma' is not finite" in json.loads(raw)["rows"][0]["error"]


def test_the_first_of_several_problems_is_reported_and_the_next_after_it() -> None:
    """Mending the reported problem brings up the next one, in a fixed order.

    ``FitGraph`` finds all bad values, bounds and scales with the parameters,
    before it looks at the graph as a whole.
    """
    graph = _graph(
        a__bogus={},
        a__center={"value": 1.5, "min": 2.0, "max": 1.0},
        b__sigma={"scale": -1.0},
    )
    a, b = (node["parameters"] for node in graph["nodes"])
    steps = [
        (
            ("invalid_bounds", "a", "center"),
            ["'a.center'", "'b.sigma'"],
            lambda: a["center"].update(min=None, max=None),
        ),
        (("unknown_parameter", "a", "bogus"), ["'b.sigma'"], lambda: a.pop("bogus")),
        (("invalid_scale", "b", "sigma"), ["'b.sigma'"], lambda: b["sigma"].pop("scale")),
    ]
    for expected, named, mend in steps:
        messages = _python_refusals(graph)
        assert len(messages) == len(named)
        assert all(name in message for name, message in zip(named, messages, strict=True))
        assert _engine_refusal(graph) == expected
        mend()
    FitGraph.model_validate(graph)
    assert _fit(graph)["success"] is True


def test_problems_of_the_graph_come_in_the_same_order_on_both_sides() -> None:
    """Each problem is the first one until it is mended, for ``FitGraph`` and the engine."""
    graph = _tied(
        ("ghost.sigma", "a.width"),
        ("b.sigma", "a.sigma"),
        ("b.sigma", "a.sigma"),
        ("b.center", "a.sigma +"),
        ("a.amplitude", "b.amplitude"),
        ("b.amplitude", "a.amplitude"),
    )
    graph["nodes"][1]["parameters"]["bogus"] = {
        "value": 1.0,
        "min": None,
        "max": None,
        "vary": True,
    }
    edges = graph["expr_edges"]
    steps = [
        (("duplicate_expr_target", "b", "sigma"), lambda: edges.pop(2)),
        (("invalid_expression", "b", "center"), lambda: edges.pop(2)),
        (("cycle", "a", "amplitude"), lambda: edges.pop()),
        (("unknown_parameter", "b", "bogus"), lambda: graph["nodes"][1]["parameters"].pop("bogus")),
        (("unknown_tie_target", "ghost", "sigma"), lambda: edges[0].update(target_node="b")),
        (("duplicate_expr_target", "b", "sigma"), lambda: edges.pop(1)),
        (("unknown_tie_reference", "a", "width"), lambda: edges[0].update(expression="a.sigma")),
    ]
    for expected, mend in steps:
        (message,) = _python_refusals(graph)
        assert f"{expected[1]}.{expected[2]}" in message
        assert _engine_refusal(graph) == expected
        mend()
    FitGraph.model_validate(graph)
    assert _fit(graph)["success"] is True


_KEYS = [f"{node}.{name}" for node in START for name in NAMES]
_TERMS = st.sampled_from(
    [*_KEYS, "a . sigma", "ghost.sigma", "a.width", "2", "1.5e-3", "x", "1..2"],
)
_EXPRESSIONS = st.one_of(
    st.lists(_TERMS, min_size=1, max_size=3).map(" + ".join),
    st.builds("-({} * {})".format, _TERMS, _TERMS),
    st.lists(st.sampled_from([*"ab.+-*/()19e ", "a.sigma", "\u00a0"]), max_size=6).map("".join),
)
_STRUCTURAL = {
    "duplicate_expr_target",
    "invalid_expression",
    "cycle",
    "unknown_tie_target",
    "unknown_tie_reference",
}


@settings(max_examples=500, deadline=None, derandomize=True)
@given(
    ties=st.lists(
        st.tuples(st.sampled_from([*_KEYS, "ghost.sigma", "b.width"]), _EXPRESSIONS),
        max_size=5,
    ),
)
def test_random_ties_are_refused_by_both_sides_or_by_none(ties: list[tuple[str, str]]) -> None:
    """The engine compiles the graph for an evaluation; a tie without a value there is no refusal."""
    graph = _tied(*ties)
    values = json.dumps(dict.fromkeys(_KEYS, 1.0))
    try:
        _core.evaluate(json.dumps(graph), values, json.dumps({"x": [[0.0]], "y": [0.0]}))
        refusal = None
    except SpecError as exc:
        assert exc.kind in _STRUCTURAL | {"tie_evaluation_failed"}
        refusal = exc if exc.kind in _STRUCTURAL else None
    if refusal is None:
        FitGraph.model_validate(graph)
    else:
        (message,) = _python_refusals(graph)
        assert f"{refusal.node}.{refusal.param}" in message


def test_nodes_may_refer_to_each_other_through_different_parameters() -> None:
    graph = _tied(("a.sigma", "b.sigma"), ("b.amplitude", "0.5 * a.amplitude"))
    result = _fit(graph)
    assert result["success"] is True
    for node, values in TRUTH.items():
        for name, value in zip(NAMES, values, strict=True):
            assert result["parameters"][f"{node}.{name}"]["value"] == pytest.approx(value, abs=1e-6)
    FitGraph.model_validate(graph)


def test_a_start_outside_its_bounds_is_fitted_from_its_projection() -> None:
    outside = _graph(b__amplitude={"value": 50.0, "min": 0.0, "max": 10.0})
    projected = _graph(b__amplitude={"value": 10.0, "min": 0.0, "max": 10.0})
    result, reference = _fit(outside), _fit(projected)
    assert result["success"] is True
    assert 0.0 <= result["parameters"]["b.amplitude"]["value"] <= 10.0
    assert result["parameters"] == reference["parameters"]
    FitGraph.model_validate(outside)


def test_a_helper_parameter_of_a_tie_is_refused_with_advice() -> None:
    """An extra fixed parameter does not become legitimate because a tie refers to it."""
    graph = _tied(("b.sigma", "a.level * a.sigma"))
    graph["nodes"][0]["parameters"]["level"] = {
        "value": 2.0,
        "min": None,
        "max": None,
        "vary": False,
    }
    advice = r"unknown parameter 'a\.level'.*amplitude, center, sigma.*belongs in its expression"
    with pytest.raises(SpecError, match=advice) as info:
        _fit(graph)
    assert (info.value.kind, info.value.node, info.value.param) == (
        "unknown_parameter",
        "a",
        "level",
    )
    with pytest.raises(ValidationError, match=advice):
        FitGraph.model_validate(graph)


def _problems(graph: Json) -> list[tuple[str, str | None, str | None]]:
    problems = json.loads(_core.validate_graph(json.dumps(graph)))
    return [(p["kind"], p["node"], p["param"]) for p in problems]


def test_all_problems_are_listed_at_once_in_a_fixed_order() -> None:
    """Exactly one entry per mistake, by parameter name within a node."""
    graph = _graph(
        a__bogus={},
        a__center={"value": 1.5, "min": 2.0, "max": 1.0},
        a__sigma={"scale": -1.0},
    )
    expected = [
        ("unknown_parameter", "a", "bogus"),
        ("invalid_bounds", "a", "center"),
        ("invalid_scale", "a", "sigma"),
    ]
    assert _problems(graph) == _problems(graph) == expected
    # A fit reports by rule, and bounds come before names.
    assert _engine_refusal(graph) == ("invalid_bounds", "a", "center")


def test_the_list_follows_the_position_of_the_nodes() -> None:
    """Not their names; a node the graph lacks comes last, a problem without a node first."""
    graph = _graph(
        a__center={"value": 1.5, "min": 2.0, "max": 1.0, "scale": 0.0},
        b__sigma={"scale": -1.0},
        b__bogus={},
    )
    graph["nodes"].reverse()
    graph["expr_edges"] = [
        {"target_node": "ghost", "target_param": "sigma", "expression": "a.sigma"},
    ]
    in_order = [
        ("unknown_parameter", "b", "bogus"),
        ("invalid_scale", "b", "sigma"),
        ("invalid_bounds", "a", "center"),
        ("invalid_scale", "a", "center"),
        ("unknown_tie_target", "ghost", "sigma"),
    ]
    assert _problems(graph) == in_order
    assert _engine_refusal(graph) == ("invalid_bounds", "a", "center")


def test_the_first_unparsable_tie_is_named_among_many() -> None:
    """By the order of the ties, not of their names (``t10`` sorts before ``t2``)."""
    ties = [(f"g{i}.sigma", "a.sigma") for i in range(12)]
    ties[2] = ("g2.sigma", "a.sigma +")
    ties[10] = ("g10.sigma", "a.sigma *")
    graph = _graph()
    template = graph["nodes"][1]
    graph["nodes"] = [graph["nodes"][0], *(template | {"id": f"g{i}"} for i in range(12))]
    graph["expr_edges"] = [
        {"target_node": t.split(".")[0], "target_param": "sigma", "expression": e} for t, e in ties
    ]
    with pytest.raises(ValidationError, match=r"'g2\.sigma' does not parse"):
        FitGraph.model_validate(graph)
    assert _engine_refusal(graph) == ("invalid_expression", "g2", "sigma")


@pytest.mark.parametrize("case", REFUSED)
def test_the_list_holds_what_a_fit_raises(case: str) -> None:
    graph, expected = REFUSED[case]
    assert expected in _problems(graph)


def test_a_graph_without_problems_gives_an_empty_list() -> None:
    assert _problems(_graph()) == []
