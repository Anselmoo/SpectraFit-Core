"""``describe`` says before the data exist what ``fit`` then does."""

from __future__ import annotations

import inspect
import json

import numpy as np
import pytest
from spectrafit_core import (
    Budget,
    FitDescription,
    FitGraph,
    FitOptions,
    MeasurementData,
    ParseError,
    SpecError,
    _core,
    describe,
    fit,
)

type Raw = dict[str, object]


def _node(
    name: str,
    model: str = "gaussian",
    scope: int | None = None,
    **values: float | Raw,
) -> Raw:
    parameters = {k: v if isinstance(v, dict) else {"value": v} for k, v in values.items()}
    return {"id": name, "model_type": model, "dataset_index": scope, "parameters": parameters}


def _peak(name: str = "g", scope: int | None = None, **values: float | Raw) -> Raw:
    return _node(name, scope=scope, **{"amplitude": 2.0, "center": 0.3, "sigma": 0.8} | values)


GRAPHS: dict[str, Raw] = {
    "one_gaussian": {"nodes": [_peak()]},
    # The ids count down, against the order of the nodes.
    "fifty_gaussians": {
        "nodes": [_peak(f"p{49 - i}", center=-24.5 + i, sigma=0.3) for i in range(50)],
    },
    # A line has slope before intercept, so the alphabet does not give the order.
    "gaussian_and_linear": {
        "nodes": [_peak("z"), _node("a", "linear", slope=0.1, intercept=0.2)],
    },
    "tied_by_expr": {
        "nodes": [_peak("z"), _peak("a", center=2.0, sigma={"value": 0.8, "expr": "z.sigma"})],
    },
    "two_datasets": {
        "nodes": [_peak("shared"), _peak("first", 0, center=-2.0), _peak("b", 1, center=2.0)],
    },
    "gaussian2d": {
        "nodes": [
            _node(
                "s",
                "gaussian2d",
                amplitude=2.0,
                center_x=0.1,
                center_y=-0.2,
                sigma_x=0.9,
                sigma_y=0.7,
            ),
        ],
    },
    "separable": {"nodes": [_peak("z", center=-1.5), _peak("a", center=1.5)]},
    "bounded": {"nodes": [_peak(center={"value": 0.3, "min": -1.0, "max": 1.0})]},
    "one_fixed": {"nodes": [_peak(center={"value": 0.3, "vary": False})]},
    "finite_difference": {"nodes": [_peak()]},
}

SOLVERS = ("auto", "trf", "lm", "dogleg", "varpro", "irls:huber")


def _options(name: str, solver: str) -> FitOptions:
    match name:
        case "finite_difference":
            return FitOptions(solver=solver, jacobian="finite_difference")
        case _:
            return FitOptions(solver=solver)


def _data(name: str) -> list[MeasurementData]:
    """Points at the start values, moved a little, with noise from a fixed seed."""
    rng = np.random.default_rng(7)
    match name:
        case "gaussian2d":
            u, v = np.meshgrid(np.linspace(-3, 3, 20), np.linspace(-3, 3, 20))
            x = np.column_stack([u.ravel(), v.ravel()])
            y = 2.1 * np.exp(-0.5 * ((u - 0.15) / 0.85) ** 2 - 0.5 * ((v + 0.2) / 0.7) ** 2).ravel()
            sets = [(x, y)]
        case "fifty_gaussians":
            x = np.linspace(-25, 25, 2000)
            y = sum(2.0 * np.exp(-0.5 * ((x - c) / 0.31) ** 2) for c in np.arange(-24.5, 25))
            sets = [(x, y)]
        case "two_datasets":
            grids = [np.linspace(-5, 5, n) for n in (150, 130)]
            sets = [
                (x, 2 * np.exp(-0.5 * ((x - 0.3) / 0.8) ** 2) + np.exp(-0.5 * (x - c) ** 2))
                for x, c in zip(grids, (-2.1, 2.1), strict=True)
            ]
        case _:
            x = np.linspace(-5, 5, 300)
            y = sum(np.exp(-0.5 * ((x - c) / 0.7) ** 2) for c in (-1.4, 0.35, 1.6))
            sets = [(x, y)]
    return [
        MeasurementData(x=x.tolist(), y=(y + rng.normal(0, 0.02, len(y))).tolist()) for x, y in sets
    ]


def test_signature_has_no_data_arrays() -> None:
    parameters = inspect.signature(describe).parameters
    assert set(parameters) == {
        "graph",
        "dataset_sizes",
        "n_dims",
        "has_sigma",
        "has_noise",
        "options",
    }
    for parameter in parameters.values():
        assert "ndarray" not in str(parameter.annotation)
        assert "float" not in str(parameter.annotation)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", GRAPHS)
def test_describe_agrees_with_the_fit(name: str, solver: str) -> None:
    data, options = _data(name), _options(name, solver)
    graph = FitGraph.model_validate(GRAPHS[name])
    plan = describe(graph, [len(d.y) for d in data], options=options)
    if plan.problems:
        with pytest.raises(SpecError) as refusal:
            fit(graph, data, options)
        assert (refusal.value.kind, refusal.value.node) == (
            plan.problems[0].kind,
            plan.problems[0].node,
        )
        return
    result = fit(graph, data, options)
    assert list(plan.free_order) == result.covariance_param_order
    assert plan.dof == result.dof
    assert plan.n_points == result.n_points
    assert plan.noise_model == result.noise_model
    assert plan.n_dims == (2 if name == "gaussian2d" else 1)
    assert plan.jacobian_kind == options.jacobian
    assert plan.jacobian_reason
    assert plan.solver_reason


def _engine_result(name: str, solver: str) -> Raw:
    data = json.dumps([d.model_dump(mode="json") for d in _data(name)])
    graph = FitGraph.model_validate(GRAPHS[name]).model_dump_json()
    return json.loads(_core.fit(graph, data, _options(name, solver).model_dump_json()))


@pytest.mark.parametrize("name", GRAPHS)
def test_auto_runs_the_solver_it_is_described_with(name: str) -> None:
    """``auto`` gives the result of the named solver bit by bit, and not that of the other one."""
    sizes = [len(d.y) for d in _data(name)]
    plan = describe(GRAPHS[name], sizes, options=_options(name, "auto"))
    assert plan.solver in {"varpro", "trf"}
    auto = _engine_result(name, "auto")
    assert auto == _engine_result(name, plan.solver)
    if plan.solver == "varpro":
        assert auto != _engine_result(name, "trf")


def test_auto_takes_both_ways() -> None:
    solvers = {
        name: describe(raw, [300, 300], options=_options(name, "auto")).solver
        for name, raw in GRAPHS.items()
    }
    varpro = {"one_gaussian", "fifty_gaussians", "gaussian_and_linear", "separable", "one_fixed"}
    assert {name for name, solver in solvers.items() if solver == "varpro"} >= varpro
    for name in ("tied_by_expr", "two_datasets", "bounded", "finite_difference"):
        assert solvers[name] == "trf", name


def test_three_mistakes_give_three_problems_in_input_order() -> None:
    raw = {
        "nodes": [
            _peak("z"),
            _peak("z", center=1.0),
            _peak("m") | {"model_type": "gausian"},
            _peak("a", sigma={"value": 1.0, "min": 2.0, "max": 0.5}),
        ],
    }
    for graph in (raw, json.dumps(json.loads(json.dumps(_full(raw))))):
        plan = describe(graph, [100])
        assert [(p.kind, p.node, p.param) for p in plan.problems] == [
            ("duplicate_node_id", "z", None),
            ("unknown_model_type", "m", None),
            ("invalid_bounds", "a", "sigma"),
        ]
        assert "gausian" in plan.problems[1].message
        assert plan == FitDescription(problems=plan.problems)


def _full(raw: Raw) -> Raw:
    """The graph with every field the engine wants spelled out."""
    nodes = []
    for node in raw["nodes"]:
        defaults = {"min": None, "max": None, "vary": True}
        nodes.append(
            node | {"parameters": {k: defaults | v for k, v in node["parameters"].items()}},
        )
    return {"schema_version": "0.1", "nodes": nodes}


def test_an_unknown_model_does_not_accuse_its_parameters() -> None:
    raw = {"nodes": [_node("m", "gaus", height=1.0, center=float("inf"))]}
    kinds = [p.kind for p in describe({"nodes": [_node("m", "gaus", height=1.0)]}, [10]).problems]
    assert kinds == ["unknown_model_type"]
    with pytest.raises(ParseError):
        describe(raw, [10])


def test_problems_beside_the_graph() -> None:
    one = GRAPHS["one_gaussian"]
    wrong_shape = describe(one, [100], n_dims=2)
    assert [p.kind for p in wrong_shape.problems] == ["dimensionality_mismatch"]
    options = FitOptions(solver="global", budget=Budget(max_nfev=3))
    assert [p.kind for p in describe(one, [100], options=options).problems] == ["invalid_option"]


@pytest.mark.parametrize("solver", ["auto", "trf", "lm", "dogleg", "irls:huber", "varpro"])
@pytest.mark.parametrize("scope", [0, 1, 7])
def test_one_dataset_takes_a_node_of_its_own_only(scope: int, solver: str) -> None:
    """With one dataset the only index is 0, as with several each index is below their number."""
    raw = {"nodes": [_peak(scope=scope)]}
    data, options = _data("one_gaussian"), FitOptions(solver=solver)
    plan = describe(raw, [len(data[0].y)], options=options)
    if scope > 0:
        assert [p.kind for p in plan.problems] == ["dataset_index_out_of_range"]
        with pytest.raises(SpecError) as refusal:
            fit(FitGraph.model_validate(raw), data, options)
        assert refusal.value.kind == "dataset_index_out_of_range"
        return
    assert plan.problems == ()
    result = fit(FitGraph.model_validate(raw), data, options)
    assert result.success
    assert (list(plan.free_order), plan.dof) == (result.covariance_param_order, result.dof)


@pytest.mark.parametrize("solver", ["auto", "trf", "lm", "dogleg", "irls:huber", "varpro"])
def test_two_datasets_refuse_a_node_of_a_third(solver: str) -> None:
    raw = {"nodes": [_peak("a", 0), _peak("b", 2)]}
    data, options = _data("two_datasets"), FitOptions(solver=solver)
    plan = describe(raw, [len(d.y) for d in data], options=options)
    assert [(p.kind, p.node) for p in plan.problems] == [("dataset_index_out_of_range", "b")]
    with pytest.raises(SpecError) as refusal:
        fit(FitGraph.model_validate(raw), data, options)
    assert (refusal.value.kind, refusal.value.node) == ("dataset_index_out_of_range", "b")


@pytest.mark.parametrize("solver", ["auto", "varpro", "trf", "global"])
def test_a_call_without_a_dataset_is_a_problem(solver: str) -> None:
    plan = describe(GRAPHS["two_datasets"], [], options=FitOptions(solver="trf"))
    assert [p.kind for p in plan.problems] == ["shape_mismatch"]
    graph = FitGraph.model_validate(GRAPHS["one_gaussian"])
    options = FitOptions(solver=solver)
    assert [p.kind for p in describe(graph, [], options=options).problems] == ["shape_mismatch"]
    with pytest.raises(ValueError, match="at least one"):
        fit(graph, [], options)


def test_noise_and_dof_follow_the_shape() -> None:
    one = GRAPHS["one_gaussian"]
    assert describe(one, [100], has_sigma=True).noise_model == "known_sigma"
    assert describe(one, [60, 40], has_sigma=[True, False]).noise_model == "partial_sigma_scaled"
    robust = FitOptions(solver="irls:huber")
    mixed = describe(one, [60, 40], has_sigma=[True, False], options=robust)
    assert mixed.noise_model == "partial_sigma_scaled"
    assert describe(one, [2]).dof == 1


def test_masked_points_are_not_among_the_sizes() -> None:
    data = _data("one_gaussian")[0]
    masked = MeasurementData(x=data.x, y=data.y, mask=[i < 20 for i in range(len(data.y))])
    graph = FitGraph.model_validate(GRAPHS["one_gaussian"])
    plan = describe(graph, [len(data.y) - 20])
    result = fit(graph, masked)
    assert plan.dof == result.dof
    assert (plan.n_points, result.n_points) == (280, 300)


def test_too_few_spare_points_show_only_in_the_fit() -> None:
    """The limit of an empty list of problems that the docstring names."""
    graph = FitGraph.model_validate({"nodes": [_peak()]})
    x = [-1.0, 0.0, 1.0]
    small = MeasurementData(x=x, y=[0.5, 1.9, 1.2])
    options = FitOptions(solver="trf", noise_scale="per_dataset")
    data = [*_data("one_gaussian"), MeasurementData(x=[0.3], y=[1.0]), small]
    assert describe(graph, [300, 1, 3], options=options).problems == ()
    with pytest.raises(SpecError) as refusal:
        fit(graph, data, options)
    assert refusal.value.kind == "too_few_spare_points"


def test_wrong_calls_raise() -> None:
    one = GRAPHS["one_gaussian"]
    with pytest.raises(SpecError, match="has_sigma"):
        describe(one, [10, 10], has_sigma=[True])
    with pytest.raises(ValueError, match="negative"):
        describe(one, [-1])
    with pytest.raises(ParseError):
        describe("{", [10])
    with pytest.raises(ParseError):
        describe({"nodes": [{"id": "g", "model_type": "gaussian"}]}, [10])


def test_the_derived_quantities_of_a_graph_are_checked_and_do_not_move_the_solver() -> None:
    plain: Raw = {"nodes": [_peak("a", center=-1.5), _peak("b", center=1.5)]}
    good = plain | {"derived": {"ratio": "a.amplitude / b.amplitude"}}
    auto = FitOptions(solver="auto")
    assert describe(good, [300], options=auto) == describe(plain, [300], options=auto)
    bad = plain | {"derived": {"p": "p + 1", "ratio": "a.amplitude / c.amplitude"}}
    problems = describe(bad, [300], options=auto).problems
    assert {p.kind for p in problems} == {"derived_cycle", "unknown_derived_name"}
    with pytest.raises(ValueError, match="circle"):
        FitGraph.model_validate(bad)


@pytest.mark.parametrize("solver", ["lm", "trf", "geodesic", "dogleg", "newton-cg", "auto"])
def test_a_root_in_a_tie_has_the_same_errors_with_finite_differences(solver: str) -> None:
    """The step follows the kernels' lengths through a tie that is not affine too."""
    tie = {"value": 0.8, "expr": "sqrt(a.sigma^2 + 0.25)"}
    graph = FitGraph.model_validate(
        {
            "nodes": [_peak("a", center=-1.6), _peak("b", center=1.6, sigma=tie)],
            "derived": {"width": "sqrt(a.sigma^2 + b.sigma^2)"},
        },
    )
    x = np.linspace(-6.0, 6.0, 301)
    curve = 3.0 * np.exp(-0.5 * ((x + 1.5) / 0.6) ** 2)
    curve += 2.0 * np.exp(-0.5 * (x - 1.5) ** 2 / 0.61)
    noise = np.random.default_rng(5).normal(0.0, 0.02, x.size)
    data = MeasurementData(x=x.tolist(), y=(curve + noise).tolist())
    exact, forced = (
        fit(graph, data, FitOptions(solver=solver, jacobian=mode))
        for mode in ("analytic", "finite_difference")
    )
    assert exact.success
    assert forced.success
    for key in ("a.sigma", "b.sigma"):
        want, got = exact.parameters[key], forced.parameters[key]
        assert want.stderr is not None
        assert got.value == pytest.approx(want.value, abs=1e-3 * want.stderr)
        assert got.stderr == pytest.approx(want.stderr, rel=1e-5)
    want, got = exact.derived["width"], forced.derived["width"]
    assert got.stderr == pytest.approx(want.stderr, rel=1e-5)


@pytest.mark.parametrize("scale", [None, "s.k_0_1 * 1.0", "s.k_0_1 / 2"])
def test_rates_that_no_fit_can_start_from_are_a_problem(scale: str | None) -> None:
    rates = {"k_0_1": 0.7, "k_1": {"value": 0.7} | ({"expr": scale} if scale else {})}
    held = {
        "center": {"value": 0.0, "vary": False},
        "sigma": {"value": 0.1, "vary": False},
        "population_0": {"value": 1.0, "vary": False},
        "population_1": {"value": 0.0, "vary": False},
    }
    node = _node("s", "kinetic_species", amplitude_0=1.0, amplitude_1=0.5, **rates, **held)
    graph = FitGraph.model_validate({"nodes": [node]})
    plan = describe(graph, [40])
    x = np.linspace(-1.0, 8.0, 40)
    data = MeasurementData(x=x, y=np.exp(-np.abs(x)))
    if scale == "s.k_0_1 / 2":
        assert not plan.problems
        assert fit(graph, data).termination is not None
        return
    assert [(p.kind, p.node) for p in plan.problems] == [("kinetic_not_diagonalisable", "s")]
    with pytest.raises(SpecError) as refusal:
        fit(graph, data)
    problem = plan.problems[0]
    assert (refusal.value.kind, str(refusal.value)) == (problem.kind, problem.message)
