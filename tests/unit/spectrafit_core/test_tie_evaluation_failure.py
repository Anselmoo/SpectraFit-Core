"""A tie that cannot be evaluated is reported, never ignored.

At the initial values of ``spectrafit_core.fit``, and at the given values of
``spectrafit_core.evaluate``, a failing tie raises ``SpecError`` with
``kind == "tie_evaluation_failed"``, naming the target node and parameter; the
message carries the target key and the cause. A trial step at which a tie
fails is rejected and the fit goes on; a fit left without an evaluable step
ends with ``success=False``, the target in the message and
``termination == "numerical_error"``; one whose budget runs out on such trials
is a budget stop. Where the steps shrink until they no longer move a parameter, as at
a tie that overflows without a division, the last trial is the accepted point itself:
``termination`` is ``"no_improvement"``, and the message names the tie after its key.
A value that is infinite or not a number is a failure like a
division by zero, at every entry point. The reported tied value is always the
tie evaluated at the reported parameters.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError
from spectrafit_core import (
    ExprEdge,
    FitGraph,
    FitOptions,
    FitResult,
    MeasurementData,
    ModelNodeSpec,
    ModelType,
    Parameter,
    Relation,
    SpecError,
    _core,
    evaluate,
    evaluate_components,
    fit,
    fit_fast,
)
from spectrafit_core.batch import BatchItemError, fit_batch
from spectrafit_core.multistart import MultistartRowError, fit_multistart

X = np.linspace(-6.0, 6.0, 81)


def _peak(node_id: str, center: float, sigma: Parameter | None = None) -> ModelNodeSpec:
    return ModelNodeSpec(
        id=node_id,
        model_type=ModelType.GAUSSIAN,
        parameters={
            "amplitude": Parameter(value=2.0),
            "center": Parameter(value=center),
            "sigma": sigma or Parameter(value=0.8, min=0.05),
        },
    )


def _data(baseline: float) -> MeasurementData:
    y = (
        2.0 * np.exp(-0.5 * ((X + 1.5) / 0.8) ** 2)
        + 2.0 * np.exp(-0.5 * ((X - 1.5) / 0.8) ** 2)
        + baseline
    )
    return MeasurementData(x=X.tolist(), y=y.tolist())


def _edge_graph(expression: str) -> FitGraph:
    return FitGraph(
        nodes=[_peak("a", -1.5), _peak("b", 1.5)],
        expr_edges=[ExprEdge(target_node="b", target_param="sigma", expression=expression)],
    )


def _param_expr_graph(expression: str) -> FitGraph:
    tied = Parameter(value=0.8, min=0.05, expr=expression)
    return FitGraph(nodes=[_peak("a", -1.5), _peak("b", 1.5, tied)])


def _assert_tie_error(err: SpecError, cause: str) -> None:
    assert (err.kind, err.node, err.param) == ("tie_evaluation_failed", "b", "sigma")
    assert "'b.sigma'" in str(err)
    assert cause in str(err)
    assert isinstance(err, ValueError)


@pytest.mark.parametrize("graph_of", [_edge_graph, _param_expr_graph])
@pytest.mark.parametrize("solver", ["lm", "trf", "lm-legacy", "global", "irls"])
def test_a_tie_dividing_by_zero_at_the_start_raises(
    graph_of: Callable[[str], FitGraph],
    solver: str,
) -> None:
    graph = graph_of("a.sigma / (a.center - a.center)")
    with pytest.raises(SpecError) as info:
        fit(graph, _data(0.0), FitOptions(solver=solver))
    _assert_tie_error(info.value, "division by zero")


def test_a_tie_on_a_missing_parameter_raises_naming_the_key() -> None:
    """``FitGraph`` refuses the tie, and so does the engine given the raw JSON."""
    with pytest.raises(ValidationError, match=r"'b\.sigma' refers to 'a\.width'"):
        _edge_graph("a.width * 1.0")
    raw = json.loads(_edge_graph("a.sigma * 1.0").model_dump_json())
    raw["expr_edges"][0]["expression"] = "a.width * 1.0"
    with pytest.raises(SpecError) as info:
        _core.fit(json.dumps(raw), _data(0.0).model_dump_json(), FitOptions().model_dump_json())
    err = info.value
    assert (err.kind, err.node, err.param) == ("unknown_tie_reference", "a", "width")
    assert "'b.sigma'" in str(err)
    assert "'a.width'" in str(err)


_INTEGER_INDICATOR = (
    "1 / ((k.c - ((k.c + 4503599627370496) - 4503599627370496)) * 1e308 * 1e308 + 1)"
)


def _no_escape_graph() -> FitGraph:
    """``b.sigma = a.sigma / indicator(k.c)``, evaluable only at integer ``k.c`` (start 1).

    ``k.c`` minus its nearest integer, times $10^{616}$, overflows unless it is
    0, so the indicator is 1 at the integers and 0 elsewhere: every step that
    moves ``k.c`` divides by zero.
    """
    background = ModelNodeSpec(
        id="k",
        model_type=ModelType.CONSTANT,
        parameters={"c": Parameter(value=1.0)},
    )
    tie = f"a.sigma / ({_INTEGER_INDICATOR})"
    return FitGraph(
        nodes=[_peak("a", -1.5), _peak("b", 1.5), background],
        expr_edges=[ExprEdge(target_node="b", target_param="sigma", expression=tie)],
    )


@pytest.mark.parametrize("solver", ["lm", "trf", "lm-legacy", "dogleg", "irls"])
def test_a_fit_without_an_evaluable_step_ends_unsuccessfully(solver: str) -> None:
    result = fit(_no_escape_graph(), _data(0.3), FitOptions(solver=solver))
    assert result.success is False
    assert result.termination == "numerical_error"
    assert result.message.startswith("tie_evaluation_failed")
    assert "b.sigma" in result.message
    assert result.parameters["k.c"].value == 1.0
    assert result.parameters["b.sigma"].value == result.parameters["a.sigma"].value


def _crossing_graph() -> FitGraph:
    """``a.center`` in $[-1.5, \\infty)$ from 0, width 2; the tie fails only at the bound."""
    tie = "a.sigma * (a.center - -1.5) / (a.center - -1.5)"
    graph = FitGraph(
        nodes=[_peak("a", 0.0), _peak("b", 1.5)],
        expr_edges=[ExprEdge(target_node="b", target_param="sigma", expression=tie)],
    )
    graph.nodes[0].parameters["center"] = Parameter(value=0.0, min=-1.5)
    graph.nodes[0].parameters["sigma"] = Parameter(value=2.0, min=0.05)
    return graph


def _crossing_data() -> MeasurementData:
    y = 2.0 * np.exp(-0.5 * ((X + 1.4) / 0.8) ** 2) + 2.0 * np.exp(-0.5 * ((X - 1.5) / 0.8) ** 2)
    return MeasurementData(x=X.tolist(), y=y.tolist())


@pytest.mark.parametrize("solver", ["lm", "trf"])
def test_a_fit_crossing_an_unevaluable_tie_on_a_trial_step_succeeds(solver: str) -> None:
    result = fit(_crossing_graph(), _crossing_data(), FitOptions(solver=solver))
    assert result.success is True
    assert result.parameters["a.center"].value == pytest.approx(-1.4, abs=1e-6)


@pytest.mark.parametrize("solver", ["lm", "trf", "lm-legacy", "dogleg", "irls"])
@pytest.mark.parametrize("expression", ["0.8 + sqrt(k.c)", "0.8 + k.c^0.5"])
def test_a_root_of_zero_ends_the_fit_and_leaves_no_nan(solver: str, expression: str) -> None:
    """The tie has the value 0.8 at ``k.c = 0``, but its derivative is infinite there."""
    graph = FitGraph(
        nodes=[_peak("a", -1.5), _peak("b", 1.5), _constant(0.0)],
        expr_edges=[ExprEdge(target_node="b", target_param="sigma", expression=expression)],
    )
    result = fit(graph, _data(0.3), FitOptions(solver=solver))
    assert result.success is False
    assert result.termination == "numerical_error"
    assert "the tie of 'b.sigma' cannot be evaluated: its derivative is not finite" in (
        result.message
    )
    assert result.parameters["b.sigma"].value == 0.8
    assert all(p.stderr is None for p in result.parameters.values())
    assert result.covariance is None


@pytest.mark.parametrize("solver", ["lm", "trf", "geodesic"])
def test_a_trial_step_outside_the_domain_of_a_root_is_rejected(solver: str) -> None:
    """``b.sigma = sqrt(k.c)`` with the best ``k.c`` near its end at 0.

    The starting step overshoots to a negative ``k.c``, where the tie has no value.
    """
    graph = FitGraph(
        nodes=[_peak("a", -1.5), _peak("b", 1.5), _constant(4.0)],
        expr_edges=[ExprEdge(target_node="b", target_param="sigma", expression="sqrt(k.c)")],
    )
    y = 2.0 * np.exp(-0.5 * ((X + 1.5) / 0.8) ** 2) + 0.3**2
    y += 2.0 * np.exp(-0.5 * ((X - 1.5) / 0.3) ** 2)
    data = MeasurementData(x=X.tolist(), y=y.tolist())
    result = fit(graph, data, FitOptions(solver=solver))
    assert result.success is True, result.message
    assert result.parameters["k.c"].value == pytest.approx(0.09, abs=1e-6)
    assert result.parameters["b.sigma"].value == pytest.approx(0.3, abs=1e-6)


def _constant(value: float) -> ModelNodeSpec:
    return ModelNodeSpec(
        id="k",
        model_type=ModelType.CONSTANT,
        parameters={"c": Parameter(value=value)},
    )


def _bounded_divisor_graph() -> FitGraph:
    """``b.sigma = a.sigma * k.c / k.c`` with ``k.c`` in $[0, 1]$ from 0.5.

    The tie equals ``a.sigma`` everywhere but at ``k.c = 0``, the bound onto
    which a baseline of $-1000$ pulls ``k.c``.
    """
    background = ModelNodeSpec(
        id="k",
        model_type=ModelType.CONSTANT,
        parameters={"c": Parameter(value=0.5, min=0.0, max=1.0)},
    )
    tie = "a.sigma * k.c / k.c"
    return FitGraph(
        nodes=[_peak("a", -1.5), _peak("b", 1.5), background],
        expr_edges=[ExprEdge(target_node="b", target_param="sigma", expression=tie)],
    )


@pytest.mark.parametrize("solver", ["lm", "trf"])
def test_a_budget_spent_on_rejected_trials_is_a_budget_stop(solver: str) -> None:
    """Every trial of a one-iteration budget is rejected at the tie: ``k.c`` stays at 0.5.

    Not the crossing graph: a step that crosses a bound is cut short of it, so
    that fit leaves the tie's singular point within the same budget and ends on
    an evaluable trial.
    """
    options = FitOptions(solver=solver, max_iterations=1)
    result = fit(_bounded_divisor_graph(), _data(-1000.0), options)
    assert result.success is False
    assert result.termination == "budget_exhausted"
    assert result.message.startswith("max_iterations")
    assert "b.sigma" in result.message
    assert result.parameters["k.c"].value == 0.5


def test_evaluate_applies_ties_and_reports_an_unevaluable_one() -> None:
    graph = _edge_graph("0.5 * a.sigma")
    params = {"a.amplitude": 2.0, "a.center": -1.5, "a.sigma": 0.8}
    params |= {"b.amplitude": 2.0, "b.center": 1.5, "b.sigma": 99.0}
    data = MeasurementData(x=[1.9], y=[0.0])
    tied_width = 0.5 * 0.8
    expected = 2.0 * np.exp(-0.5 * (0.4 / tied_width) ** 2)
    assert evaluate_components(graph, params, data)["b"][0] == pytest.approx(expected)
    bad = _edge_graph("a.sigma / (a.center - a.center)")
    for call in (evaluate, evaluate_components):
        with pytest.raises(SpecError) as info:
            call(bad, params, data)
        _assert_tie_error(info.value, "division by zero")
        assert str(info.value).endswith("at the given values")


_INFINITE = "its value is infinite"
_NAN = "its value is not a number"
_PARAMS = {
    "a.amplitude": 2.0,
    "a.center": -1.5,
    "a.sigma": 0.8,
    "b.amplitude": 2.0,
    "b.center": 1.5,
    "b.sigma": 0.8,
}
_NOT_EVALUABLE = [
    ("1e308 * 1e308", _INFINITE),
    ("a.sigma / 1e-320", _INFINITE),
    ("1e308 * 1e308 - 1e308 * 1e308", _NAN),
    ("1e308 * 1e308 * 0 + 1", _NAN),
    ("a.sigma / 0", "expr division by zero"),
    ("sqrt(0.5 - a.sigma)", "expr the square root of a negative number"),
    ("(0.5 - a.sigma)^1.5", "expr a negative number to a fractional power"),
    ("(a.sigma - a.sigma) ** -1", "expr zero to a negative power"),
]
_SOLVERS = [
    "lm",
    "lm-legacy",
    "trf",
    "geodesic",
    "dogleg",
    "newton-cg",
    "global",
    "auto",
    "irls",
    "varpro",
]


def _array_call(graph: FitGraph) -> tuple[str, np.ndarray, np.ndarray, None, list[int], int, str]:
    data = _data(0.0)
    y = np.asarray(data.y)
    return graph.model_dump_json(), X, y, None, [X.size], 1, FitOptions().model_dump_json()


def _json_call(graph: FitGraph) -> tuple[str, str, str]:
    data = _data(0.0).model_dump_json()
    return graph.model_dump_json(), data, FitOptions().model_dump_json()


def _evaluate_call(graph: FitGraph) -> tuple[str, str, str]:
    return graph.model_dump_json(), json.dumps(_PARAMS), _data(0.0).model_dump_json()


_RAISING_ENTRY_POINTS: dict[str, Callable[[FitGraph], object]] = {
    "fit": lambda g: fit(g, _data(0.0)),
    "fit_fast": lambda g: fit_fast(g, _data(0.0)),
    "evaluate": lambda g: evaluate(g, _PARAMS, _data(0.0)),
    "evaluate_components": lambda g: evaluate_components(g, _PARAMS, _data(0.0)),
    "_core.fit": lambda g: _core.fit(*_json_call(g)),
    "_core.fit_arrays": lambda g: _core.fit_arrays(*_array_call(g)),
    "_core.fit_arrays_numpy": lambda g: _core.fit_arrays_numpy(*_array_call(g)),
    "_core.evaluate": lambda g: _core.evaluate(*_evaluate_call(g)),
    "_core.evaluate_components": lambda g: _core.evaluate_components(*_evaluate_call(g)),
}


@pytest.mark.parametrize(("expression", "cause"), _NOT_EVALUABLE)
@pytest.mark.parametrize("entry_point", _RAISING_ENTRY_POINTS)
def test_every_entry_point_refuses_a_tie_without_a_finite_value(
    entry_point: str,
    expression: str,
    cause: str,
) -> None:
    with pytest.raises(SpecError) as info:
        _RAISING_ENTRY_POINTS[entry_point](_edge_graph(expression))
    _assert_tie_error(info.value, cause)
    where = "the given values" if "evaluate" in entry_point else "the initial values"
    assert str(info.value).endswith(f"{cause} at {where}")


@pytest.mark.parametrize(("expression", "cause"), _NOT_EVALUABLE)
def test_batch_and_multistart_report_a_tie_without_a_finite_value_per_row(
    expression: str,
    cause: str,
) -> None:
    graph = _edge_graph(expression)
    items = fit_batch(graph, [_data(0.0), _data(0.5)])
    starts = np.array([[2.0, -1.5, 0.8, 2.0, 1.5]] * 2)
    rows = fit_multistart(graph, starts, _data(0.0)).rows
    assert len(items) == len(rows) == 2
    for entry in [*items, *rows]:
        assert isinstance(entry, BatchItemError | MultistartRowError)
        assert entry.message.endswith(
            f"the tie of 'b.sigma' cannot be evaluated: {cause} at the initial values",
        )


@pytest.mark.parametrize(("expression", "cause"), _NOT_EVALUABLE)
@pytest.mark.parametrize("solver", _SOLVERS)
def test_every_solver_refuses_a_tie_without_a_finite_value(
    solver: str,
    expression: str,
    cause: str,
) -> None:
    with pytest.raises(SpecError) as info:
        fit(_edge_graph(expression), _data(0.0), FitOptions(solver=solver))
    _assert_tie_error(info.value, cause)


@given(
    value=st.floats(allow_nan=False, allow_infinity=False),
    factor=st.floats(allow_nan=False, allow_infinity=False, min_value=0.0),
)
def test_evaluate_refuses_a_tie_exactly_when_its_value_is_not_finite(
    value: float,
    factor: float,
) -> None:
    """The height of ``b`` is ``value * factor``, zero and subnormal products included."""
    graph = _edge_graph("a.sigma")
    graph.expr_edges[0] = ExprEdge(
        target_node="b",
        target_param="amplitude",
        expression=f"a.amplitude * {factor!r}",
    )
    params = _PARAMS | {"a.amplitude": value}
    at_center = MeasurementData(x=[1.5], y=[0.0])
    product = value * factor
    if np.isfinite(product):
        assert evaluate_components(graph, params, at_center)["b"][0] == product
    else:
        with pytest.raises(SpecError, match=_INFINITE):
            evaluate_components(graph, params, at_center)


@pytest.mark.parametrize("solver", ["lm", "trf", "lm-legacy", "dogleg", "irls", "global"])
def test_a_fit_whose_every_step_overflows_a_tie_ends_at_a_finite_tie(solver: str) -> None:
    """Off the integers of ``k.c`` the tie is infinite; no returned value is ``null``."""
    graph = _no_escape_graph()
    graph.expr_edges[0] = ExprEdge(
        target_node="b",
        target_param="sigma",
        expression=f"a.sigma / ({_INTEGER_INDICATOR} + 1e-320)",
    )
    result = fit(graph, _data(0.3), FitOptions(solver=solver, seed=7))
    assert result.success is False
    assert result.termination == "numerical_error"
    assert result.message.startswith("tie_evaluation_failed")
    assert _INFINITE in result.message
    assert all(np.isfinite(p.value) for p in result.parameters.values())
    assert result.parameters["b.sigma"].value == result.parameters["a.sigma"].value


_INSTALLED_START = 0.1 / 11.0 * 11.0


def _scaled_start(expression: str) -> tuple[FitGraph, MeasurementData]:
    """``k.c`` from 0.1 with scale 11, which the solver installs as ``_INSTALLED_START``."""
    nodes = [
        ModelNodeSpec(
            id="k",
            model_type=ModelType.CONSTANT,
            parameters={"c": Parameter(value=0.1, scale=11.0)},
        ),
        ModelNodeSpec(
            id="t",
            model_type=ModelType.CONSTANT,
            parameters={"c": Parameter(value=0.0, vary=False)},
        ),
    ]
    edge = ExprEdge(target_node="t", target_param="c", expression=expression)
    data = MeasurementData(x=[0.0, 1.0, 2.0], y=[1.0, 1.0, 1.0], sigma=[1.0, 1.0, 1.0])
    return FitGraph(nodes=nodes, expr_edges=[edge]), data


@pytest.mark.parametrize(
    ("expression", "cause"),
    [
        ("((k.c - 0.1) * 1e308) * 1e308", _INFINITE),
        (f"1 / (k.c - {_INSTALLED_START!r})", "expr division by zero"),
    ],
)
@pytest.mark.parametrize("solver", [s for s in _SOLVERS if s not in {"global", "varpro"}])
def test_a_tie_failing_at_the_start_the_solver_installs_raises(
    solver: str,
    expression: str,
    cause: str,
) -> None:
    """The tie evaluates at the given 0.1, but not at the last digit beside it."""
    assert _INSTALLED_START != 0.1
    graph, data = _scaled_start(expression)
    options = FitOptions(solver=solver)
    message = f"the tie of 't.c' cannot be evaluated: {cause} at the initial values"
    for call in (fit, fit_fast):
        with pytest.raises(SpecError) as info:
            call(graph, data, options)
        err = info.value
        assert (err.kind, err.node, err.param) == ("tie_evaluation_failed", "t", "c")
        assert str(err) == message
    rows = [
        *fit_batch(graph, [data, data], options),
        *fit_multistart(graph, np.array([[0.1]]), data, options).rows,
    ]
    assert len(rows) == 3
    for row in rows:
        assert isinstance(row, BatchItemError | MultistartRowError)
        assert row.message.endswith(message)


_OFF_INTEGERS = "((k.c - ((k.c + 4503599627370496) - 4503599627370496)) * 1e308 * 1e308)"
"""0 at the integers of ``k.c`` and infinite elsewhere, without a division."""

_REJECTED = (
    "; tie_not_evaluable (at least one trial step was rejected: the tie of 'b.sigma' cannot be "
    "evaluated: its value is infinite)"
)
_KEY = "no_improvement_possible"
_STEPPING = ["lm", "trf", "geodesic", "dogleg", "newton-cg", "irls", "auto"]


def _overflowing_graph(expression: str = f"a.sigma + {_OFF_INTEGERS}") -> FitGraph:
    """``_no_escape_graph`` with a tie that overflows, and does not divide, off ``k.c = 1``."""
    graph = _no_escape_graph()
    graph.expr_edges[0] = ExprEdge(target_node="b", target_param="sigma", expression=expression)
    return graph


@pytest.mark.parametrize(
    "expression",
    [f"a.sigma + {_OFF_INTEGERS}", f"a.sigma + {_OFF_INTEGERS} * {_OFF_INTEGERS}"],
)
@pytest.mark.parametrize("solver", [*_STEPPING, "global"])
def test_a_fit_stuck_at_a_tie_without_a_division_names_it(solver: str, expression: str) -> None:
    result = fit(_overflowing_graph(expression), _data(0.3), FitOptions(solver=solver, seed=7))
    assert result.success is False
    assert result.termination == "no_improvement"
    assert result.message.split(";")[0] == _KEY
    assert result.message == _KEY + _REJECTED
    assert all(np.isfinite(p.value) for p in result.parameters.values())
    assert result.parameters["k.c"].value == 1.0
    assert result.parameters["b.sigma"].value == result.parameters["a.sigma"].value


@pytest.mark.parametrize(
    ("start", "options", "solver"),
    [
        *((0.0, {}, solver) for solver in _STEPPING),
        *((1.0, {"jacobian": "finite_difference"}, solver) for solver in ("lm", "trf", "dogleg")),
    ],
)
def test_such_a_tie_is_named_as_the_reason_where_no_last_trial_evaluates(
    start: float,
    options: dict[str, Any],
    solver: str,
) -> None:
    """At 0 a step never becomes too short to move ``k.c``; a difference needs a second point."""
    graph = _overflowing_graph()
    graph.nodes[2].parameters["c"] = Parameter(value=start)
    result = fit(graph, _data(0.3), FitOptions(solver=solver, **options))
    assert (result.success, result.termination) == (False, "numerical_error")
    assert result.message.startswith("tie_evaluation_failed: the tie of 'b.sigma' cannot be")
    assert result.parameters["k.c"].value == start


def _masked(data: MeasurementData) -> MeasurementData:
    return data.model_copy(update={"mask": [i == 3 for i in range(X.size)]})


def _two_datasets() -> list[MeasurementData]:
    """Two spectra without ``sigma``, whose noise scales are estimated over several fits."""
    noise = np.random.default_rng(3).normal(0.0, 0.02, X.size)
    y = np.asarray(_data(0.3).y)
    return [MeasurementData(x=X.tolist(), y=(y + part * noise).tolist()) for part in (1.0, -2.0)]


def _related_graph() -> FitGraph:
    """The two centres keep their order, for which the solver replaces one of them."""
    graph = _overflowing_graph()
    order = Relation.ordered("a.center", "b.center")
    return FitGraph(nodes=graph.nodes, expr_edges=graph.expr_edges, relations=[order])


def _multistart() -> list[object]:
    """Two starts, in the order of the free parameters, both at ``k.c = 1``."""
    starts = np.array([[2.0, -1.5, 0.8, 2.0, 1.5, 1.0]] * 2)
    return list(fit_multistart(_overflowing_graph(), starts, _data(0.3)).rows)


_STUCK_CALLS: dict[str, Callable[[], object]] = {
    "fit_fast": lambda: fit_fast(_overflowing_graph(), _data(0.3))[0],
    "relation": lambda: fit(_related_graph(), _data(0.3)),
    "batch": lambda: fit_batch(_overflowing_graph(), [_data(0.3), _data(0.4)]),
    "multistart": _multistart,
    "chunked lm": lambda: fit(
        _overflowing_graph(),
        _data(0.3),
        FitOptions(jacobian_mode="chunked"),
    ),
    "chunked trf": lambda: fit(
        _overflowing_graph(),
        _data(0.3),
        FitOptions(solver="trf", jacobian_mode="chunked"),
    ),
    "counts": lambda: fit(
        _overflowing_graph(),
        MeasurementData(x=X.tolist(), y=np.round(_data(3.0).y).tolist()),
        FitOptions(objective="poisson"),
    ),
    "mask": lambda: fit(_overflowing_graph(), _masked(_data(0.3))),
    "global with a mask": lambda: fit(
        _overflowing_graph(),
        _masked(_data(0.3)),
        FitOptions(solver="global", seed=7),
    ),
    "estimated noise": lambda: fit(_overflowing_graph(), _two_datasets()),
    "irls with estimated noise": lambda: fit(
        _overflowing_graph(),
        _two_datasets(),
        FitOptions(solver="irls"),
    ),
}


@pytest.mark.parametrize("call", _STUCK_CALLS)
def test_every_way_to_fit_names_the_tie_it_is_stuck_at(call: str) -> None:
    outcome = _STUCK_CALLS[call]()
    results = outcome if isinstance(outcome, list) else [outcome]
    for result in results:
        assert isinstance(result, FitResult)
        assert (result.success, result.termination) == (False, "no_improvement")
        assert result.message == _KEY + _REJECTED


@pytest.mark.parametrize("solver", ["lm", "trf"])
def test_a_success_that_met_a_failing_tie_has_the_plain_message(solver: str) -> None:
    result = fit(_crossing_graph(), _crossing_data(), FitOptions(solver=solver))
    assert result.success is True
    assert result.message == result.termination


@pytest.mark.parametrize("solver", _STEPPING)
def test_a_stationary_end_among_failing_ties_stays_a_plain_success(solver: str) -> None:
    """The best ``k.c`` is $10^{-5}$ off the integer it cannot leave.

    A Gauss-Newton step would gain $10^{-8}$ of the misfit, too little for the end point not to be
    stationary, so ``"no_improvement_possible"`` is a success here. The rule reads that key as the
    whole message.
    """
    ripple = 0.1 * (-1.0) ** np.arange(X.size)
    ripple[[0, -1]] /= 2.0
    y = np.asarray(_data(1.00001).y) + ripple
    data = MeasurementData(x=X.tolist(), y=y.tolist())
    result = fit(_overflowing_graph(), data, FitOptions(solver=solver))
    assert (result.success, result.termination) == (True, "no_improvement")
    assert result.message == _KEY


@pytest.mark.parametrize("solver", ["lm", "trf", "geodesic", "newton-cg", "irls", "auto"])
def test_a_tie_that_failed_before_the_last_accepted_step_is_not_named(solver: str) -> None:
    r"""The height of a peak is the integer nearest to ``k.amplitude``, from 5 towards 1.3.

    The first step, to about 1.3, meets the root of a negative number, a shorter one is accepted. At the
    end every step gives the same height or a worse one, and each has a value.
    """

    def peak(node_id: str, center: float) -> ModelNodeSpec:
        return ModelNodeSpec(
            id=node_id,
            model_type=ModelType.GAUSSIAN,
            parameters={
                "amplitude": Parameter(value=5.0),
                "center": Parameter(value=center, vary=False),
                "sigma": Parameter(value=0.8, vary=False),
            },
        )

    nearest = "(k.amplitude + 4503599627370496) - 4503599627370496"
    tie = f"{nearest} + 0 * sqrt((k.amplitude - 1.3)^2 - 0.001)"
    graph = FitGraph(
        nodes=[peak("t", 0.0), peak("k", 1e6)],
        expr_edges=[ExprEdge(target_node="t", target_param="amplitude", expression=tie)],
    )
    y = 1.3 * np.exp(-0.5 * (X / 0.8) ** 2)
    data = MeasurementData(x=X.tolist(), y=y.tolist())
    result = fit(graph, data, FitOptions(solver=solver))
    assert (result.success, result.termination) == (False, "no_improvement")
    assert result.n_iter >= 1
    assert result.message == _KEY


def _fixed_width_peak(node_id: str, height: Parameter, center: float) -> ModelNodeSpec:
    return ModelNodeSpec(
        id=node_id,
        model_type=ModelType.GAUSSIAN,
        parameters={
            "amplitude": height,
            "center": Parameter(value=center, vary=False),
            "sigma": Parameter(value=0.8, vary=False),
        },
    )


@pytest.mark.parametrize("solver", ["lm", "trf", "geodesic", "irls", "auto", "global"])
def test_a_collapsed_peak_and_not_the_tie_is_the_reason_named(solver: str) -> None:
    """The fit is taken back for its collapsed peaks, although steps failed at the tie too."""
    ripple = 0.1 * (-1.0) ** np.arange(X.size)
    ripple[[0, -1]] /= 2.0
    collapsed = _fixed_width_peak("b", Parameter(value=0.0, vary=False), 1.5)
    collapsed.parameters["sigma"] = Parameter(value=0.8)
    graph = FitGraph(
        nodes=[_fixed_width_peak("a", Parameter(value=1e-9), -1.5), collapsed, _constant(1.0)],
        expr_edges=_overflowing_graph().expr_edges,
    )
    data = MeasurementData(x=X.tolist(), y=(1.00001 + ripple).tolist())
    result = fit(graph, data, FitOptions(solver=solver, seed=7))
    assert (result.success, result.termination) == (False, "no_improvement")
    assert result.message.startswith("degenerate_fit (r2=-1.0")
    assert result.message.endswith(" < 0, peak amplitude collapsed)")


@pytest.mark.parametrize("solver", ["lm", "trf", "geodesic", "newton-cg", "irls", "auto"])
def test_the_note_says_what_happened_and_not_why_the_fit_ended(solver: str) -> None:
    """The height is the integer nearest to ``k.amplitude``, from 1, and the data want 1.3.

    No step changes the height for the better, so the fit ends in the same place with and without the
    root, which has no value within 0.001 of 1.3. The first step meets it there. That one trial is
    enough for the note, which therefore names no reason for the end.
    """
    nearest = "((k.amplitude + 4503599627370496) - 4503599627370496)"
    root = " + 0 * sqrt((k.amplitude - 1.3)^2 - 0.000001)"
    data = MeasurementData(x=X.tolist(), y=(1.3 * np.exp(-0.5 * (X / 0.8) ** 2)).tolist())

    def fitted(expression: str) -> FitResult:
        graph = FitGraph(
            nodes=[
                _fixed_width_peak("t", Parameter(value=1.0), 0.0),
                _fixed_width_peak("k", Parameter(value=1.0), 1e6),
            ],
            expr_edges=[ExprEdge(target_node="t", target_param="amplitude", expression=expression)],
        )
        return fit(graph, data, FitOptions(solver=solver))

    plain, noted = fitted(nearest), fitted(nearest + root)
    assert plain.message == _KEY
    assert noted.message == (
        f"{_KEY}; tie_not_evaluable (at least one trial step was rejected: the tie of 't.amplitude' "
        "cannot be evaluated: expr the square root of a negative number)"
    )
    for result in (plain, noted):
        assert (result.success, result.termination, result.n_iter) == (False, "no_improvement", 0)
        assert result.parameters["k.amplitude"].value == 1.0
    assert noted.rss == plain.rss
