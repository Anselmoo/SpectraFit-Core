"""The options of the search of ``solver="global"``: its update, its first population, its minima.

The reference for the search is a model of it written here with NumPy: the generator from its published
constants, the draws in the documented order and the cost as a plain sum of squares.
"""

from __future__ import annotations

import json
from collections.abc import Iterator

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import ValidationError
from spectrafit_core import (
    Budget,
    ExprEdge,
    FitDescription,
    FitGraph,
    FitOptions,
    FitResult,
    MeasurementData,
    ModelNodeSpec,
    ModelType,
    Parameter,
    Relation,
    SpecError,
    describe,
    fit,
)
from spectrafit_core.multistart import fit_multistart

type Array = NDArray[np.float64]
type Box = tuple[float, float]

_BOUNDS: dict[str, Box] = {"amplitude": (0.0, 3.0), "center": (-3.0, 3.0), "sigma": (0.2, 1.0)}
_SIGMA = 0.02
_X = np.linspace(-4.0, 4.0, 200)
_SEEDS = (1, 2, 3)
_OTHER_SOLVERS = (
    "lm",
    "lm-legacy",
    "trf",
    "geodesic",
    "dogleg",
    "newton-cg",
    "irls",
    "varpro",
    "nnls",
    "auto",
)


def _peak(name: str, center: float) -> ModelNodeSpec:
    start = {"amplitude": 0.8, "center": center, "sigma": 0.6}
    parameters = {
        key: Parameter(value=value, min=_BOUNDS[key][0], max=_BOUNDS[key][1])
        for key, value in start.items()
    }
    return ModelNodeSpec(id=name, model_type=ModelType.GAUSSIAN, parameters=parameters)


def _pair() -> FitGraph:
    """Two peaks with the same bounds: exchanging their names changes nothing."""
    return FitGraph(nodes=[_peak("a", -0.5), _peak("b", 0.5)])


def _data() -> MeasurementData:
    """Two equal peaks at -1 and 1 with noise, so that chi2 is not rounding."""
    clean = sum(np.exp(-((_X - c) ** 2) / (2 * 0.5**2)) for c in (-1.0, 1.0))
    y = clean + _SIGMA * np.random.default_rng(5).standard_normal(_X.size)
    return MeasurementData(x=_X, y=y, sigma=np.full(_X.size, _SIGMA))


def _y() -> Array:
    return np.asarray(_data().y, dtype=np.float64)


def _describe(graph: FitGraph, options: FitOptions | None = None) -> FitDescription:
    return describe(graph, [_X.size], has_sigma=True, options=options)


def _order() -> list[str]:
    return list(_describe(_pair()).free_order)


def _draws(seed: int) -> Iterator[float]:
    """The 64-bit linear congruential generator with Knuth's MMIX constants, as numbers in [0, 1)."""
    state = seed
    while True:
        state = (state * 6364136223846793005 + 1442695040888963407) % 2**64
        yield (state >> 11) / 2**53


def _curve(order: list[str], values: Array) -> Array:
    p = dict(zip(order, values, strict=True))
    return sum(
        p[f"{n}.amplitude"] * np.exp(-((_X - p[f"{n}.center"]) ** 2) / (2 * p[f"{n}.sigma"] ** 2))
        for n in ("a", "b")
    )


def _model_search(
    seed: int,
    generations: int,
    *,
    generational: bool,
    first: Array | None = None,
) -> tuple[Array, int]:
    """The final population, best first, and the number of draws."""
    order, y, source = _order(), _y(), _draws(seed)
    count = 0

    def draw() -> float:
        nonlocal count
        count += 1
        return next(source)

    def cost(values: Array) -> float:
        return 0.5 * float(np.sum(((_curve(order, values) - y) / _SIGMA) ** 2))

    low, high = np.array([_BOUNDS[key.split(".")[1]] for key in order]).T
    if first is None:
        size = 15 * len(order)
        rows = [
            [lo + (hi - lo) * draw() for lo, hi in zip(low, high, strict=True)] for _ in range(size)
        ]
        population = np.array(rows)
    else:
        population = first.copy()
    costs = np.array([cost(row) for row in population])
    for _ in range(generations):
        before = population.copy() if generational else population
        for i in range(len(population)):
            others = [j for j in range(len(population)) if j != i]
            for k in range(3):
                j = k + int(draw() * (len(others) - k))
                others[k], others[j] = others[j], others[k]
            a, b, c = others[:3]
            trial = before[a] + 0.8 * (before[b] - before[c])
            kept = int(draw() * len(order))
            for j in range(len(order)):
                if j != kept and draw() >= 0.9:
                    trial[j] = before[i][j]
            trial = np.clip(trial, low, high)
            found = cost(trial)
            if found < costs[i]:
                costs[i] = found
                population[i] = trial
    return population[np.argsort(costs, kind="stable")], count


def _distance(result: FitResult, population: Array) -> float:
    """How far the start of the winning refinement is from the nearest of the twelve best."""
    start = np.asarray(result.init_fit)
    order = _order()
    return min(float(np.abs(_curve(order, row) - start).max()) for row in population[:12])


def _options(**options: object) -> FitOptions:
    return FitOptions.model_validate({"solver": "global", "seed": 7, **options})


# --------------------------------------------------------------------------------------------------
# The update
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("update", ["immediate", "generational"])
def test_the_search_takes_the_steps_of_its_numpy_model(update: str) -> None:
    """15 generations end in the population of the model with this update, and not of the other."""
    result = fit(_pair(), _data(), _options(de_update=update, budget=Budget(max_iter=15)))
    generational = update == "generational"
    population, draws = _model_search(7, 15, generational=generational)
    other, _ = _model_search(7, 15, generational=not generational)
    assert result.n_de_generations == 15
    assert result.rng is not None
    assert result.rng.draws == draws == 90 * 6 + 15 * 90 * (3 + 1 + 5)
    assert _distance(result, population) < 1e-9
    assert _distance(result, other) > 1e-3


def test_the_result_names_the_search_and_its_generator() -> None:
    """The variant stands in ``global_algorithm``, the generator in ``rng``."""
    named = {
        update: fit(_pair(), _data(), _options(de_update=update))
        for update in ("immediate", "generational")
    }
    assert named["immediate"].global_algorithm == "de/rand/1/bin"
    assert named["generational"].global_algorithm == "de/rand/1/bin;generational"
    for result in named.values():
        assert result.success
        assert result.rng is not None
        assert result.rng.algorithm == "lcg64_mmix_v1"
        assert FitResult.model_validate_json(result.model_dump_json()) == result
    assert fit(_pair(), _data()).global_algorithm is None


def test_the_default_is_the_search_that_replaces_at_once() -> None:
    """Leaving the option out and naming the default give one result."""
    left_out, named = (
        fit(_pair(), _data(), o) for o in (_options(), _options(de_update="immediate"))
    )
    assert left_out == named


# --------------------------------------------------------------------------------------------------
# The first population
# --------------------------------------------------------------------------------------------------


def _rows(count: int) -> Array:
    low, high = np.array([_BOUNDS[key.split(".")[1]] for key in _order()]).T
    return np.random.default_rng(3).uniform(low, high, (count, len(low)))


def test_a_population_of_one_point_stays_there() -> None:
    """All differences are zero, so the refinement starts at exactly the given row.

    Both peaks of the graph start at one place, from where the fit cannot tell them apart. So the
    start values, which are refined as well, do not give the result.
    """
    row = _rows(1)
    options = _options(de_init=np.repeat(row, 5, axis=0), budget=Budget(max_iter=3))
    graph = FitGraph(nodes=[_peak("a", 0.0), _peak("b", 0.0)])
    result = fit(graph, _data(), options)
    assert np.abs(np.asarray(result.init_fit) - _curve(_order(), row[0])).max() < 1e-14
    assert result.rng is not None
    assert result.rng.draws == 3 * 5 * (3 + 1 + 5)


@pytest.mark.parametrize("update", ["immediate", "generational"])
def test_a_search_goes_on_from_the_given_rows(update: str) -> None:
    rows = _rows(24)
    options = _options(de_init=rows, de_update=update, budget=Budget(max_iter=15))
    result = fit(_pair(), _data(), options)
    population, draws = _model_search(7, 15, generational=update == "generational", first=rows)
    assert result.rng is not None
    assert result.rng.draws == draws
    assert _distance(result, population) < 1e-9


def test_a_row_outside_the_range_of_the_data_is_not_moved() -> None:
    """A centre without bounds is searched within the data; a given row widens that range."""
    graph = FitGraph(
        nodes=[
            ModelNodeSpec(
                id="a",
                model_type=ModelType.GAUSSIAN,
                parameters={
                    "amplitude": Parameter(value=1.0),
                    "center": Parameter(value=0.0),
                    "sigma": Parameter(value=1.0),
                },
            ),
        ],
    )
    y = np.exp(-((_X - 3.5) ** 2) / 2.0) + 0.02 * np.random.default_rng(4).standard_normal(_X.size)
    point = {"a.amplitude": 1.5, "a.center": 4.3, "a.sigma": 1.2}
    rows = [[point[key] for key in _describe(graph).free_order]] * 4
    result = fit(graph, MeasurementData(x=_X, y=y), _options(de_init=rows))
    assert _X[-1] == 4.0
    want = 1.5 * np.exp(-((_X - 4.3) ** 2) / (2 * 1.2**2))
    assert np.abs(np.asarray(result.init_fit) - want).max() < 1e-14
    assert result.success
    assert result.parameters["a.center"].value == pytest.approx(3.5, abs=0.05)


@pytest.mark.parametrize(
    ("change", "kind", "text"),
    [
        (lambda rows: rows[:, :5], "shape_mismatch", "row 0 has 5 values"),
        (lambda rows: rows[:3], "shape_mismatch", "at least 4 rows"),
        (lambda rows: rows[:0], "shape_mismatch", "at least 4 rows"),
        (lambda rows: [*rows.tolist()[:4], [0.5]], "shape_mismatch", "row 4 has 1 values"),
        (lambda rows: rows + 10.0, "invalid_option", "outside its bounds"),
    ],
)
def test_a_population_that_does_not_fit_is_refused(change: object, kind: str, text: str) -> None:
    assert callable(change)
    options = _options(de_init=change(_rows(6)))
    with pytest.raises(SpecError, match=text) as caught:
        fit(_pair(), _data(), options)
    assert caught.value.kind == kind
    assert [problem.kind for problem in _describe(_pair(), options).problems] == [kind]


def test_a_population_with_a_value_that_is_no_number_is_refused() -> None:
    rows = _rows(6)
    rows[2, 1] = np.nan
    with pytest.raises(ValidationError, match="finite"):
        _options(de_init=rows)
    with pytest.raises(ValidationError):
        _options(de_init=rows[0])


def test_a_population_beside_relations_is_refused() -> None:
    """The search has other variables there than the parameters of the graph."""
    graph = FitGraph(nodes=_pair().nodes, relations=[Relation.ordered("a.center", "b.center")])
    options = _options(de_init=_rows(6))
    with pytest.raises(SpecError, match="relations") as caught:
        fit(graph, _data(), options)
    assert caught.value.kind == "unsupported_by_solver"
    assert _describe(graph, options).problems[0].kind == "unsupported_by_solver"


def test_the_budget_counts_the_given_rows() -> None:
    """Two populations of 6 rows need 12 evaluations, not the 180 of a drawn one."""
    options = _options(de_init=_rows(6), budget=Budget(max_nfev=12))
    assert not _describe(_pair(), options).problems
    assert fit(_pair(), _data(), options).n_de_generations == 0
    with pytest.raises(SpecError, match="at least 12"):
        fit(_pair(), _data(), _options(de_init=_rows(6), budget=Budget(max_nfev=11)))


# --------------------------------------------------------------------------------------------------
# The minima
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("update", ["immediate", "generational"])
@pytest.mark.parametrize("seed", _SEEDS)
def test_both_namings_of_two_equal_peaks_are_returned(seed: int, update: str) -> None:
    result = fit(_pair(), _data(), _options(seed=seed, de_update=update, de_refine_top_k=3))
    assert len(result.minima) == 2
    first, second = result.minima
    assert abs(first.parameters["a.center"] - second.parameters["a.center"]) >= 1.0
    assert abs(first.parameters["b.center"] - second.parameters["b.center"]) >= 1.0
    assert first.chi2 == pytest.approx(second.chi2, rel=1e-9)
    assert first.chi2 == result.chi2
    assert first.parameters == {key: result.parameters[key].value for key in _order()}
    # Independent of the engine: the sum of squares at the reported values.
    for row in result.minima:
        curve = _curve(_order(), np.array([row.parameters[key] for key in _order()]))
        assert row.chi2 == pytest.approx(float(np.sum(((curve - _y()) / _SIGMA) ** 2)), rel=1e-9)


def test_one_minimum_is_one_row_and_the_option_changes_nothing_else() -> None:
    plain = fit(_pair(), _data(), _options())
    one = fit(_pair(), _data(), _options(de_refine_top_k=1))
    assert plain.minima == []
    assert "minima" not in json.loads(plain.model_dump_json())
    assert len(one.minima) == 1
    assert one.minima[0].parameters == {key: plain.parameters[key].value for key in _order()}
    assert one.model_copy(update={"minima": []}) == plain


def test_the_minima_are_starts_of_a_multi_start_fit() -> None:
    """In the order of the covariance the rows are the ``starts`` of ``fit_multistart``."""
    result = fit(_pair(), _data(), _options(de_refine_top_k=3))
    starts = [[row.parameters[key] for key in _order()] for row in result.minima]
    again = fit_multistart(_pair(), starts, _data())
    assert again.free_keys == _order()
    for row, full in zip(result.minima, again.rows, strict=True):
        assert isinstance(full, FitResult)
        assert full.success
        assert full.chi2 == pytest.approx(row.chi2, rel=1e-9)


def test_the_minima_name_the_parameters_of_the_graph() -> None:
    """With a tie, a shared width, a mask or a relation a row has the free parameters of the result."""
    nodes = _pair().nodes
    width = Parameter(value=0.6, min=0.2, max=1.0)
    shared = [
        ModelNodeSpec(
            id=node.id,
            model_type=node.model_type,
            parameters={key: node.parameters[key] for key in ("amplitude", "center")},
            shared={"sigma": "width"},
        )
        for node in nodes
    ]
    graphs = {
        "tie": FitGraph(
            nodes=nodes,
            expr_edges=[ExprEdge(target_node="b", target_param="sigma", expression="a.sigma")],
        ),
        "shared": FitGraph(nodes=shared, parameters={"width": width}),
        "relation": FitGraph(nodes=nodes, relations=[Relation.ordered("a.center", "b.center")]),
    }
    mask = [i % 9 == 0 for i in range(_X.size)]
    data = _data().model_copy(update={"mask": mask})
    for name, graph in graphs.items():
        result = fit(graph, data, _options(de_refine_top_k=3))
        assert result.success, name
        assert result.covariance_param_order is not None
        expected = {key: result.parameters[key].value for key in result.covariance_param_order}
        assert result.minima[0].parameters == expected, name
        assert len(result.minima) == (1 if name == "relation" else 2), name
        for row in result.minima:
            assert set(row.parameters) == set(expected), name


# --------------------------------------------------------------------------------------------------
# What the options do elsewhere
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("solver", _OTHER_SOLVERS)
@pytest.mark.parametrize(
    "option",
    [{"de_update": "generational"}, {"de_init": [[0.5] * 6] * 4}, {"de_refine_top_k": 2}],
    ids=lambda option: next(iter(option)),
)
def test_another_solver_refuses_an_option_of_the_search(
    solver: str,
    option: dict[str, object],
) -> None:
    options = FitOptions.model_validate({"solver": solver, **option})
    with pytest.raises(SpecError, match=next(iter(option))) as caught:
        fit(_pair(), _data(), options)
    assert caught.value.kind == "unsupported_by_solver"
    assert "unsupported_by_solver" in {p.kind for p in _describe(_pair(), options).problems}


def test_options_without_these_fields_are_written_as_before() -> None:
    written = json.loads(FitOptions(solver="global").model_dump_json())
    assert written["schema_version"] == "0.1"
    assert not [key for key in written if key.startswith("de_")]
    used = json.loads(_options(de_refine_top_k=2).model_dump_json())
    assert used["schema_version"] == "0.2"
    assert used["de_refine_top_k"] == 2
    assert "de_init" not in used
    options = _options(de_init=_rows(5), de_update="generational")
    read = FitOptions.model_validate_json(options.model_dump_json())
    assert read.model_dump() == options.model_dump()


def test_no_minimum_at_all_cannot_be_asked_for() -> None:
    with pytest.raises(ValidationError):
        _options(de_refine_top_k=0)
