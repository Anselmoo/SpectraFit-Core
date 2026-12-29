r"""Limits on the difference and the ratio of two parameters.

The expected numbers come from outside the engine: closed forms, a Jacobian written in NumPy, and SciPy on
the problem with the active limit put in by hand.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from typing import TYPE_CHECKING

import numpy as np
import pytest
import spectrafit_core as sc
from pydantic import ValidationError
from scipy.optimize import least_squares
from spectrafit_core import _core
from spectrafit_core.batch import fit_batch
from spectrafit_core.multistart import fit_multistart

if TYPE_CHECKING:
    from collections.abc import Callable

X = np.linspace(-4.0, 4.0, 161)
NOISE = 0.01
HONOURED = [
    "auto",
    "lm",
    "lm-legacy",
    "trf",
    "geodesic",
    "dogleg",
    "newton-cg",
    "irls",
    "global",
]
SHORT_OF_A_BOUND = ["lm-legacy", "dogleg", "newton-cg"]
WITH_HISTORY = ["lm", "trf", "geodesic"]


def gaussian(a: float, c: float, s: float) -> np.ndarray:
    return a * np.exp(-0.5 * ((X - c) / s) ** 2)


def gradient(a: float, c: float, s: float) -> np.ndarray:
    """The derivatives over amplitude, centre and width, as columns."""
    u = (X - c) / s
    e = np.exp(-0.5 * u**2)
    return np.column_stack([e, a * e * u / s, a * e * u**2 / s])


def peak(name: str, a: float, c: float, s: float = 0.5, **limits: dict) -> sc.ModelNodeSpec:
    start = {"amplitude": a, "center": c, "sigma": s}
    box = {"sigma": {"min": 0.05}} | limits
    parameters = {k: sc.Parameter(value=v, **box.get(k, {})) for k, v in start.items()}
    return sc.ModelNodeSpec(id=name, model_type=sc.ModelType.GAUSSIAN, parameters=parameters)


def data(y: np.ndarray) -> sc.MeasurementData:
    return sc.MeasurementData(x=X.tolist(), y=y.tolist(), sigma=[NOISE] * X.size)


def noisy(*peaks: tuple[float, float, float], seed: int = 11) -> sc.MeasurementData:
    noise = np.random.default_rng(seed).normal(size=X.size) * NOISE
    return data(sum(gaussian(*p) for p in peaks) + noise)


def options(solver: str = "lm", **more: object) -> sc.FitOptions:
    return sc.FitOptions(solver=solver, tolerance=1e-12, **more)


def values(result: sc.FitResult) -> dict[str, float]:
    return {key: p.value for key, p in result.parameters.items()}


ORDER = sc.Relation.ordered("a.center", "b.center")
RATIO = sc.Relation.ratio("b.amplitude", "a.amplitude", 0.4, 0.6)
TWO = ((1.0, -0.7, 0.5), (0.5, 0.7, 0.5))


def two(relations: list[sc.Relation], **limits: dict) -> sc.FitGraph:
    nodes = [peak("a", 0.9, -0.5, **limits), peak("b", 0.45, 0.6, **limits)]
    return sc.FitGraph(nodes=nodes, relations=relations)


# --- the limits hold at every step -----------------------------------------------------------------


@pytest.mark.parametrize("solver", WITH_HISTORY)
@pytest.mark.parametrize("truth", [0.5, 0.8, 0.2])
def test_every_step_keeps_the_limits(solver: str, truth: float) -> None:
    """Starts far off, an order the data push against, and ratios inside and outside the limits."""
    found = noisy((1.0, 0.0, 0.5), (truth, 0.0, 0.9))
    graph = sc.FitGraph(
        nodes=[peak("a", 2.0, -1.5), peak("b", 1.0, 1.5, 0.8)],
        relations=[ORDER, RATIO],
    )
    result = sc.fit(graph, found, options(solver))
    order = result.covariance_param_order
    assert order == [f"{n}.{p}" for n in "ab" for p in ("amplitude", "center", "sigma")]
    steps = [dict(zip(order, row, strict=True)) for row in result.params_history]
    assert len(steps) > 3
    assert all(ORDER.value(step) >= 0.0 for step in steps)
    rounding = 2 * np.finfo(float).eps
    assert all(0.4 * (1 - rounding) <= RATIO.value(s) <= 0.6 * (1 + rounding) for s in steps)
    assert steps[-1] == pytest.approx(values(result), rel=1e-14, abs=1e-14)


def test_the_steps_are_in_units_of_the_scale() -> None:
    def scaled(scale: float | None) -> sc.FitResult:
        nodes = [
            peak("a", 0.9, -0.5),
            peak("b", 0.45, 0.6, center={"scale": scale}, amplitude={"scale": scale}),
        ]
        graph = sc.FitGraph(nodes=nodes, relations=[ORDER, RATIO])
        return sc.fit(graph, noisy(*TWO), options())

    result = scaled(4.0)
    last = dict(zip(result.covariance_param_order, result.params_history[-1], strict=True))
    assert 4.0 * last["b.center"] == pytest.approx(result.parameters["b.center"].value, rel=1e-13)
    assert 4.0 * last["b.amplitude"] == pytest.approx(
        result.parameters["b.amplitude"].value,
        rel=1e-13,
    )
    plain = scaled(None)
    assert values(result) == pytest.approx(values(plain), rel=1e-7)


# --- standard errors ---------------------------------------------------------------------------------


@pytest.mark.parametrize("solver", ["lm", "trf", "geodesic", "dogleg", "newton-cg", "lm-legacy"])
def test_the_error_of_a_gap_is_the_propagated_one(solver: str) -> None:
    ratio = sc.Relation.ratio("b.amplitude", "a.amplitude", 0.1, 2.0)
    result = sc.fit(two([ORDER, ratio]), noisy(*TWO), options(solver))
    order, at = result.covariance_param_order, values(result)
    covariance = np.asarray(result.covariance)

    a, b = ([at[f"{n}.{p}"] for p in ("amplitude", "center", "sigma")] for n in "ab")
    jacobian = np.hstack([gradient(*a), gradient(*b)]) / NOISE
    expected = np.linalg.inv(jacobian.T @ jacobian)
    size = np.sqrt(np.diag(expected))
    np.testing.assert_allclose(covariance / np.outer(size, size), expected / np.outer(size, size),
                               rtol=0.0, atol=1e-10)  # fmt: skip
    for i, key in enumerate(order):
        assert result.parameters[key].stderr == pytest.approx(size[i], rel=1e-10)

    gap = np.zeros(6)
    gap[[order.index("b.center"), order.index("a.center")]] = 1.0, -1.0
    quotient = np.zeros(6)
    quotient[order.index("b.amplitude")] = 1.0 / a[0]
    quotient[order.index("a.amplitude")] = -b[0] / a[0] ** 2
    for found, g in zip(result.relations, (gap, quotient), strict=True):
        assert found.active is None
        assert found.stderr == pytest.approx(math.sqrt(g @ covariance @ g), rel=1e-10)
        assert found.stderr == pytest.approx(math.sqrt(g @ expected @ g), rel=1e-10)


def test_a_derived_gap_has_the_same_error() -> None:
    graph = two([ORDER]).model_copy(update={"derived": {"gap": "b.center - a.center"}})
    result = sc.fit(graph, noisy(*TWO), options())
    assert result.derived["gap"].stderr == pytest.approx(result.relations[0].stderr, rel=1e-10)
    assert result.derived["gap"].value == pytest.approx(result.relations[0].value, rel=1e-13)


@pytest.mark.parametrize("solver", [s for s in HONOURED if s not in SHORT_OF_A_BOUND])
def test_only_the_relation_on_its_limit_is_active(solver: str) -> None:
    """The data want a ratio of 0.8; the best fit within the limits has 0.6 and is found by SciPy."""
    found = noisy((1.0, -0.7, 0.5), (0.8, 0.7, 0.5))
    seeded = {"seed": 3} if solver == "global" else {}
    box = {"center": {"min": -3.0, "max": 3.0}, "sigma": {"min": 0.05, "max": 2.0}}
    result = sc.fit(two([ORDER, RATIO], **box), found, options(solver, **seeded))
    order, ratio = result.relations
    assert (order.active, ratio.active) == (None, "upper")
    assert ratio.stderr is None
    assert ratio.value == pytest.approx(0.6, rel=1e-15)
    assert order.stderr is not None
    warned = [w for w in result.warnings if w.kind == "relation_active"]
    assert [w.parameters for w in warned] == [("b.amplitude", "a.amplitude")]
    assert result.success
    if solver == "irls":
        return

    y = np.asarray(found.y)

    def misfit(p: np.ndarray) -> np.ndarray:
        a, c, s, d, t = p
        return (gaussian(a, c, s) + gaussian(0.6 * a, d, t) - y) / NOISE

    def slope(p: np.ndarray) -> np.ndarray:
        a, c, s, d, t = p
        first, second = gradient(a, c, s), gradient(0.6 * a, d, t)
        height = first[:, 0] + 0.6 * second[:, 0]
        return np.column_stack([height, first[:, 1:], second[:, 1:]]) / NOISE

    start = [1.0, -0.7, 0.5, 0.7, 0.5]
    best = least_squares(misfit, start, slope, xtol=1e-15, ftol=1e-15, gtol=1e-15)
    error = np.sqrt(np.diag(np.linalg.inv(slope(best.x).T @ slope(best.x))))
    names = ["a.amplitude", "a.center", "a.sigma", "b.center", "b.sigma"]
    for name, value, stderr in zip(names, best.x, error, strict=True):
        assert result.parameters[name].value == pytest.approx(value, abs=1e-3 * stderr)
        assert result.parameters[name].stderr == pytest.approx(stderr, rel=1e-4)
    assert result.parameters["b.amplitude"].stderr == pytest.approx(0.6 * error[0], rel=1e-4)


@pytest.mark.parametrize("solver", SHORT_OF_A_BOUND)
def test_solvers_that_stop_short_of_a_bound_say_so_with_a_relation(solver: str) -> None:
    """These three creep along a bound and stop early, also with a plain one; no success is claimed."""
    found = noisy((1.0, -0.7, 0.5), (0.8, 0.7, 0.5))
    result = sc.fit(two([ORDER, RATIO]), found, options(solver))
    assert not result.success
    assert ORDER.holds(values(result))
    assert 0.4 <= result.relations[1].value <= 0.6 * (1 + 2 * np.finfo(float).eps)
    assert [r.stderr for r in result.relations] == [None, None]


def test_an_order_on_its_limit_joins_the_centres() -> None:
    """The peak that has to be the upper one lies below: both end at one place, with one error."""
    found = noisy((1.0, 0.6, 0.4), (0.7, -0.4, 0.9))
    fixed = {"sigma": {"vary": False}, "amplitude": {"min": 0.2}}
    nodes = [peak("a", 1.0, 0.0, 0.4, **fixed), peak("b", 0.7, 0.1, 0.9, **fixed)]
    graph = sc.FitGraph(nodes=nodes, relations=[ORDER], derived={"gap": "b.center - a.center"})
    result = sc.fit(graph, found, options())
    (order,) = result.relations
    assert (order.active, order.value, order.stderr) == ("lower", 0.0, None)
    a, b = result.parameters["a.center"], result.parameters["b.center"]
    assert a.value == b.value
    assert a.stderr == b.stderr
    assert a.at_bound is None
    # Nothing of the error of the difference is left but rounding.
    assert (result.derived["gap"].stderr, result.derived["gap"].stderr_reason) == (None, "at_bound")
    with pytest.raises(sc.SpecError, match="is at its limit"):
        sc.bands(graph, result, X[:5])


# --- the bounds of the parameters --------------------------------------------------------------------


def test_the_bounds_of_both_parameters_hold() -> None:
    """Both peaks lie above the window of the centres: the upper one ends on its bound."""
    window = {"center": {"min": -1.0, "max": 0.5}}
    nodes = [peak("a", 0.9, -0.5, **window), peak("b", 0.45, 0.2, **window)]
    graph = sc.FitGraph(nodes=nodes, relations=[ORDER])
    for solver in WITH_HISTORY:
        result = sc.fit(graph, noisy((1.0, -0.9, 0.5), (0.5, 0.7, 0.5)), options(solver))
        a, b = result.parameters["a.center"], result.parameters["b.center"]
        assert (b.value, b.at_bound, b.stderr, b.stderr_reason) == (0.5, "upper", None, "at_bound")
        assert (b.min, b.max, a.min, a.max) == (-1.0, 0.5, -1.0, 0.5)
        assert a.at_bound is None
        assert a.stderr is not None
        assert result.relations[0].active is None
        assert result.relations[0].stderr == pytest.approx(a.stderr, rel=1e-12)
        at = [result.covariance_param_order.index(k) for k in ("a.center", "b.center")]
        for row in result.params_history:
            assert -1.0 <= row[at[0]] <= row[at[1]] <= 0.5


def test_both_parameters_on_one_bound() -> None:
    """Two centres that both want to leave their window at the top have no room between them."""
    window = {"center": {"min": -1.0, "max": 0.5}, "amplitude": {"min": 0.2}}
    nodes = [peak("a", 0.9, 0.3, 0.4, **window), peak("b", 0.45, 0.4, 0.9, **window)]
    graph = sc.FitGraph(nodes=nodes, relations=[ORDER])
    result = sc.fit(graph, noisy((1.0, 0.8, 0.4), (0.7, 0.9, 0.9)), options())
    a, b = result.parameters["a.center"], result.parameters["b.center"]
    for centre in (a, b):
        found = (centre.value, centre.at_bound, centre.stderr, centre.stderr_reason)
        assert found == (0.5, "upper", None, "at_bound")
    assert (result.relations[0].value, result.relations[0].active) == (0.0, "lower")
    assert result.relations[0].stderr is None
    assert result.parameters["a.amplitude"].stderr is not None


def test_a_tie_on_a_gap_that_is_fixed_has_no_error() -> None:
    """The width of ``c`` is the gap plus a constant; an active order leaves it no error."""
    free = {"amplitude": {"min": 0.2}}
    third = peak("c", 0.5, 2.5)
    width = sc.Parameter(value=0.4, expr="0.4 + b.center - a.center")
    third = third.model_copy(update={"parameters": third.parameters | {"sigma": width}})
    nodes = [peak("a", 1.0, -1.0, 0.3, **free), peak("b", 0.7, -0.8, 0.9, **free), third]
    graph = sc.FitGraph(nodes=nodes, relations=[ORDER])
    truth = ((1.0, -1.0, 0.3), (0.7, -1.2, 0.9), (0.5, 2.5, 0.4))
    result = sc.fit(graph, noisy(*truth), options())
    assert result.relations[0].active == "lower"
    tied = result.parameters["c.sigma"]
    assert (tied.stderr, tied.stderr_reason) == (None, "relation_active")
    assert tied.value == pytest.approx(0.4, rel=1e-15)


def test_bounds_that_no_solver_keeps_are_refused() -> None:
    """The lower end of the window of ``b`` is once its own bound and once the order."""
    nodes = [
        peak("a", 0.9, -0.5, center={"min": -1.0, "max": 1.0}),
        peak("b", 0.45, 0.6, center={"min": 0.0, "max": 0.9}),
    ]
    relations = [ORDER, sc.Relation(kind="gap", parameter="c.center", reference="b.center")]
    third = peak("c", 0.4, 0.8, center={"min": 0.5, "max": 2.0})
    with pytest.raises(ValidationError, match="cannot be kept together with the m"):
        sc.FitGraph(nodes=[*nodes, third], relations=relations)


def test_a_relation_to_a_held_parameter_is_a_bound() -> None:
    nodes = [
        peak("a", 1.0, 0.2, center={"vary": False}),
        peak("b", 0.45, 0.9, amplitude={"min": 0.3}),
    ]
    graph = sc.FitGraph(nodes=nodes, relations=[ORDER])
    result = sc.fit(graph, noisy((1.0, 0.2, 0.5), (0.5, -0.6, 0.5)), options())
    b = result.parameters["b.center"]
    assert (b.value, b.at_bound, b.stderr, b.stderr_reason) == (0.2, None, None, "relation_active")
    assert b.min == -math.inf
    assert result.relations[0].active == "lower"
    free = sc.fit(graph, noisy((1.0, 0.2, 0.5), (0.5, 0.9, 0.5)), options())
    assert free.relations[0].active is None
    expected = free.parameters["b.center"].stderr
    assert free.relations[0].stderr == pytest.approx(expected, rel=1e-12)


# --- names, chains and the rest of a graph -----------------------------------------------------------


def test_starts_in_the_wrong_order_are_sorted() -> None:
    nodes = [peak("a", 0.8, 0.8), peak("b", 0.8, -0.8)]
    result = sc.fit(sc.FitGraph(nodes=nodes, relations=[ORDER]), noisy(*TWO), options())
    assert result.parameters["a.center"].value == pytest.approx(-0.7, abs=0.02)
    assert result.parameters["b.center"].value == pytest.approx(0.7, abs=0.02)
    assert result.relations[0].active is None


def test_a_chain_gives_what_the_fit_without_it_gives() -> None:
    """In the interior a relation changes nothing: neither the values nor the covariance."""
    truth = ((1.0, -2.0, 0.4), (0.5, 0.0, 0.5), (0.8, 1.8, 0.4))
    window = {"center": {"min": -3.5, "max": 3.5}}
    nodes = [
        peak("a", 0.9, -1.8, **window),
        peak("b", 0.5, 0.2, **window),
        peak("c", 0.9, 2.0, **window),
    ]
    chain = [ORDER, sc.Relation.ordered("b.center", "c.center", gap=0.5), RATIO]
    related = sc.fit(sc.FitGraph(nodes=nodes, relations=chain), noisy(*truth), options())
    alone = sc.fit(sc.FitGraph(nodes=nodes), noisy(*truth), options())
    assert [r.active for r in related.relations] == [None, None, None]
    assert values(related) == pytest.approx(values(alone), abs=1e-7)
    assert related.covariance_param_order == alone.covariance_param_order
    size = np.sqrt(np.diag(alone.covariance))
    np.testing.assert_allclose(
        np.asarray(related.covariance) / np.outer(size, size),
        np.asarray(alone.covariance) / np.outer(size, size),
        atol=1e-6,
    )
    assert related.dof == alone.dof
    assert set(related.parameters) == set(alone.parameters)
    assert set(related.components) == {"a", "b", "c"}
    grid = np.linspace(-3.0, 3.0, 7)
    ours = sc.bands(sc.FitGraph(nodes=nodes, relations=chain), related, grid)
    theirs = sc.bands(sc.FitGraph(nodes=nodes), alone, grid)
    np.testing.assert_allclose(ours.confidence, theirs.confidence, atol=1e-7)


def test_shared_parameters_and_datasets() -> None:
    """Two datasets with one pair of centres that both share."""
    truth = ((1.0, -0.7, 0.5), (0.5, 0.7, 0.5))
    centres = {"low": sc.Parameter(value=-0.4), "high": sc.Parameter(value=0.4)}

    def node(name: str, a: float, dataset: int, centre: str) -> sc.ModelNodeSpec:
        own = {"amplitude": sc.Parameter(value=a), "sigma": sc.Parameter(value=0.45, min=0.05)}
        return sc.ModelNodeSpec(id=name, model_type=sc.ModelType.GAUSSIAN, parameters=own,
                                shared={"center": centre}, dataset_index=dataset)  # fmt: skip

    nodes = [node(f"{c}{d}", 0.8, d, c) for d in (0, 1) for c in ("low", "high")]
    graph = sc.FitGraph(
        nodes=nodes,
        parameters=centres,
        relations=[sc.Relation.ordered("low", "high")],
    )
    result = sc.fit(graph, [noisy(*truth), noisy(*truth, seed=12)], options())
    (order,) = result.relations
    assert (order.parameter, order.reference) == ("high", "low")
    at = [result.covariance_param_order.index(k) for k in ("high", "low")]
    block = np.asarray(result.covariance)[np.ix_(at, at)]
    expected = math.sqrt(block[0, 0] + block[1, 1] - 2 * block[0, 1])
    assert order.stderr == pytest.approx(expected, rel=1e-10)
    assert result.parameters["low"].value == pytest.approx(-0.7, abs=0.02)


def test_a_graph_with_an_operator() -> None:
    kernel = sc.Operator(id="res", kind="broaden", inputs=["a", "b"], kernel="gaussian",
                         parameters={"sigma": sc.Parameter(value=0.3, vary=False)})  # fmt: skip
    graph = two([ORDER]).model_copy(update={"operators": [kernel]})
    broad = math.hypot(0.4, 0.3)
    truth = [(h * 0.4 / broad, c, broad) for h, c in ((1.0, -0.8), (0.5, 0.8))]
    result = sc.fit(graph, noisy(*truth), options())
    assert result.parameters["a.sigma"].value == pytest.approx(0.4, abs=0.02)
    assert result.relations[0].stderr is not None
    assert set(result.components) == {"a", "b"}


def test_describe_speaks_of_the_parameters() -> None:
    told = sc.describe(two([ORDER, RATIO]), [X.size], options=options("auto"))
    assert told.problems == ()
    assert told.solver == "trf"
    assert told.free_order == sc.describe(two([]), [X.size]).free_order
    assert "relation0" not in told.model_dump_json()


@pytest.mark.parametrize("solver", ["varpro", "nnls"])
def test_solvers_that_cannot_keep_a_relation_refuse(solver: str) -> None:
    with pytest.raises(sc.SpecError, match="does not support relations") as refused:
        sc.fit(two([ORDER]), noisy(*TWO), sc.FitOptions(solver=solver))
    assert refused.value.kind == "unsupported_by_solver"
    told = sc.describe(two([ORDER]), [X.size], options=sc.FitOptions(solver=solver))
    assert [p.kind for p in told.problems] == ["unsupported_by_solver"]


@pytest.mark.parametrize("solver", HONOURED)
def test_every_other_solver_keeps_the_order(solver: str) -> None:
    """The start has the names the wrong way round, so a solver that ignored the order would show."""
    box = {"center": {"min": -3.0, "max": 3.0}, "sigma": {"min": 0.2, "max": 1.0}}
    nodes = [peak("a", 0.8, 0.5, **box), peak("b", 0.8, -0.5, **box)]
    seeded = {"seed": 5} if solver == "global" else {}
    graph = sc.FitGraph(nodes=nodes, relations=[ORDER])
    result = sc.fit(graph, noisy(*TWO), options(solver, **seeded))
    assert result.success
    assert ORDER.holds(values(result))
    assert result.parameters["b.center"].value == pytest.approx(0.7, abs=0.03)


def test_the_other_ways_to_fit_keep_the_relations() -> None:
    """Without the arrays, many spectra at once, and many starts, one of them the wrong way round."""
    graph, found = two([ORDER, RATIO]), noisy(*TWO)
    single = sc.fit(graph, found, options())
    fast, _ = sc.fit_fast(graph, found, options())
    (outcome,) = fit_batch(graph, [found], options())
    for other in (fast, outcome):
        assert values(other) == values(single)
        assert other.relations == single.relations
    start = [0.9, -0.5, 0.5, 0.45, 0.6, 0.5]
    exchanged = [0.9, 0.6, 0.5, 0.45, -0.5, 0.5]
    many = fit_multistart(graph, [start, exchanged], found, options())
    assert many.free_keys == single.covariance_param_order
    for one in many.rows:
        assert values(one) == pytest.approx(values(single), abs=1e-7)


# --- refusals before any evaluation ------------------------------------------------------------------

type Broken = Callable[[], list[sc.Relation]]

REFUSED: dict[str, tuple[Broken, str]] = {
    "contradiction": (
        lambda: [ORDER, sc.Relation.ordered("b.center", "a.center")],
        "relation_cycle",
    ),
    "circle": (
        lambda: [
            ORDER,
            sc.Relation.ordered("b.center", "c.center"),
            sc.Relation.ordered("c.center", "a.center"),
        ],
        "relation_cycle",
    ),
    "unknown parameter": (
        lambda: [sc.Relation.ordered("a.center", "b.position")],
        "unknown_relation_parameter",
    ),
    "unknown node": (
        lambda: [sc.Relation.ordered("d.center", "b.center")],
        "unknown_relation_parameter",
    ),
    "twice": (lambda: [ORDER, ORDER], "invalid_relation"),
    "itself": (lambda: [sc.Relation.ordered("a.center", "a.center")], "invalid_relation"),
    "negative ratio": (
        lambda: [sc.Relation.ratio("a.amplitude", "b.amplitude", -1.0, 1.0)],
        "invalid_relation",
    ),
}


@pytest.mark.parametrize("case", REFUSED)
def test_broken_relations_are_refused_before_an_evaluation(case: str) -> None:
    """The check gets no data at all, and a fit names the relation and not the table that an
    evaluation would leave."""
    make, kind = REFUSED[case]
    table = sc.ReferenceTable(x=[0.0, 1.0, 2.0, 3.0], y=[0.0, 1.0, 1.0, 0.0])
    short = sc.ModelNodeSpec(
        id="t",
        model_type=sc.ModelType.REFERENCE,
        parameters={"amplitude": sc.Parameter(value=1.0), "shift": sc.Parameter(value=0.0)},
        table=table,
    )
    nodes = [peak("a", 1.0, -1.0), peak("b", 1.0, 0.0), peak("c", 1.0, 1.0)]
    with pytest.raises(ValidationError):
        sc.FitGraph(nodes=nodes, relations=make())
    payload = json.loads(sc.FitGraph(nodes=[*nodes, short]).model_dump_json())
    payload["relations"] = [json.loads(r.model_dump_json()) for r in make()]
    problems = json.loads(_core.validate_graph(json.dumps(payload)))
    assert {p["kind"] for p in problems} == {kind}
    with pytest.raises(sc.SpecError) as refused:
        _core.fit(
            json.dumps(payload),
            noisy(*TWO).model_dump_json(),
            sc.FitOptions().model_dump_json(),
        )
    assert refused.value.kind == kind


def test_the_name_of_a_limit_is_checked() -> None:
    for wrong in ({"min": 1.0, "max": 1.0}, {"min": 2.0, "max": 1.0}, {"min": math.nan}):
        with pytest.raises(ValidationError):
            sc.Relation(kind="gap", parameter="a.center", reference="b.center", **wrong)


# --- the wire ------------------------------------------------------------------------------------------


def test_a_graph_with_relations_has_the_new_version_and_reads_back() -> None:
    graph = two([ORDER, RATIO])
    written = graph.model_dump_json()
    assert json.loads(written)["schema_version"] == "0.2"
    assert json.loads(written)["relations"][0]["max"] is None
    assert sc.FitGraph.model_validate_json(written) == graph


def test_a_request_without_relations_is_written_and_answered_as_before() -> None:
    graph = two([])
    assert "relations" not in graph.model_dump_json()
    assert json.loads(graph.model_dump_json())["schema_version"] == "0.1"
    result = sc.fit(graph, noisy(*TWO), options())
    assert "relations" not in result.model_dump_json()


def test_a_result_with_relations_reads_back() -> None:
    result = sc.fit(two([ORDER, RATIO]), noisy(*TWO), options())
    text = result.model_dump_json()
    assert "relation0" not in text
    assert sc.FitResult.model_validate_json(text) == result


def test_the_canonical_form_does_not_depend_on_the_order_of_relations() -> None:
    texts = {two(r).to_canonical_json() for r in ([ORDER, RATIO], [RATIO, ORDER])}
    assert len(texts) == 1
    assert "hidden" not in texts.pop()


_LONG_CHAIN = """
import spectrafit_core as sc

n = 1000
nodes = [
    sc.ModelNodeSpec(
        id=f"p{i}",
        model_type="gaussian",
        parameters={
            "amplitude": sc.Parameter(value=1.0),
            "sigma": sc.Parameter(value=1.0),
            "center": sc.Parameter(value=float(i), min=-1.0, max=float(n)),
        },
    )
    for i in range(n)
]
order = [sc.Relation.ordered(f"p{i}.center", f"p{i + 1}.center") for i in range(n - 1)]
start = held_bytes()
graph = sc.FitGraph(nodes=nodes, relations=order)
print(len(graph.relations), peak_bytes() - start)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no resource module")
def test_a_long_chain_is_planned_in_little_memory(measure_memory: str) -> None:
    """Every parameter of a chain can be its root, but a graph is made only for the chosen one.

    A graph for each of them takes some 3 GB here. The process of its own shows the peak of this
    call alone.
    """
    run = subprocess.run(
        [sys.executable, "-c", measure_memory + _LONG_CHAIN],
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    relations, peak = map(int, run.stdout.split())
    assert relations == 999
    assert peak < 400 * 2**20
