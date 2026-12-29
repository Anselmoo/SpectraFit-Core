r"""A measured reference curve as a model: against SciPy, its shift and the end of its table."""

from __future__ import annotations

import json
from itertools import pairwise

import numpy as np
import pytest
from pydantic import ValidationError
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from spectrafit_core import (
    Budget,
    FitGraph,
    FitOptions,
    MeasurementData,
    ModelNodeSpec,
    OutOfTableError,
    Parameter,
    ReferenceTable,
    SpecError,
    compose,
    evaluate,
    fit,
    gaussian,
    reference,
)
from spectrafit_core.batch import BatchItemError, fit_batch

GRID = np.linspace(-6.0, 6.0, 61)
TABLE = ReferenceTable(x=GRID, y=np.exp(-0.5 * GRID**2) + 0.3 * np.exp(-0.5 * (GRID - 2) ** 2))
CURVE = PchipInterpolator(TABLE.x, TABLE.y)


def _graph(amplitude: float = 1.0, shift: float = 0.0, table: ReferenceTable = TABLE) -> FitGraph:
    return compose([reference("r", table=table, amplitude=amplitude, shift=shift)]).build()


def test_the_curve_is_the_one_of_scipy() -> None:
    x = np.linspace(-5.7, 5.4, 333)
    got = evaluate(
        _graph(2.5, 0.25),
        {"r.amplitude": 2.5, "r.shift": 0.25},
        MeasurementData(x=x, y=np.zeros(x.size)),
    )
    np.testing.assert_allclose(got, 2.5 * CURVE(x - 0.25), rtol=0, atol=1e-14)


def test_fit_finds_scale_and_shift_like_scipy() -> None:
    x = np.linspace(-5.0, 5.0, 120)
    rng = np.random.default_rng(4)
    sigma = np.full(x.size, 0.02)
    y = 1.7 * CURVE(x - 0.31) + sigma * rng.normal(size=x.size)
    result = fit(_graph(), MeasurementData(x=x, y=y, sigma=sigma), FitOptions(solver="trf"))
    scipy = least_squares(
        lambda p: (p[0] * CURVE(x - p[1]) - y) / sigma,
        [1.0, 0.0],
        xtol=1e-15,
        ftol=1e-15,
        gtol=1e-15,
    )
    errors = np.sqrt(np.diag(np.linalg.inv(scipy.jac.T @ scipy.jac)))
    assert result.success
    for name, value, error in zip(("amplitude", "shift"), scipy.x, errors, strict=True):
        parameter = result.parameters[f"r.{name}"]
        assert parameter.value == pytest.approx(value, abs=1e-6 * error)
        assert parameter.stderr == pytest.approx(error, rel=1e-4)


def test_a_point_outside_the_table_is_an_error() -> None:
    x = np.linspace(-5.0, 7.0, 13)
    with pytest.raises(OutOfTableError) as caught:
        evaluate(
            _graph(),
            {"r.amplitude": 1.0, "r.shift": 0.0},
            MeasurementData(x=x, y=np.zeros(x.size)),
        )
    error = caught.value
    assert isinstance(error, SpecError)
    assert (error.kind, error.node, error.index, error.dataset) == ("out_of_table", "r", 12, None)
    # The start of a fit: 1.5 takes the first point below the table.
    data = MeasurementData(x=x[:11], y=np.ones(11))
    with pytest.raises(OutOfTableError) as caught:
        fit(_graph(shift=1.5), data)
    assert caught.value.index == 0


@pytest.mark.parametrize(
    "solver",
    ["auto", "lm", "trf", "geodesic", "dogleg", "newton-cg", "varpro"],
)
def test_a_shift_stops_at_the_end_of_the_table(solver: str) -> None:
    """The best shift is 1.2, and the data leave room for 0.4."""
    x = np.linspace(-5.6, 5.6, 90)
    y = np.exp(-0.5 * (x - 1.2) ** 2)
    result = fit(_graph(), MeasurementData(x=x, y=y), FitOptions(solver=solver))
    assert not result.success
    assert result.message.startswith("out_of_table")
    assert result.covariance is None
    assert abs(result.parameters["r.shift"].value) <= 0.4 + 1e-9


def test_a_table_can_go_on() -> None:
    table = TABLE.model_copy(update={"extrapolate": True})
    x = np.array([-6.05, 0.0, 6.1])
    goes_on = PchipInterpolator(TABLE.x, TABLE.y, extrapolate=True)
    got = evaluate(
        _graph(table=table),
        {"r.amplitude": 1.0, "r.shift": 0.0},
        MeasurementData(x=x, y=np.zeros(x.size)),
    )
    np.testing.assert_allclose(got, goes_on(x), rtol=1e-12)


def test_one_item_outside_the_table_does_not_stop_a_batch() -> None:
    inside = np.linspace(-5.0, 5.0, 50)
    items = [MeasurementData(x=x, y=2 * CURVE(inside)) for x in (inside, inside + 9, inside)]
    first, outside, last = fit_batch(_graph(), items)
    assert isinstance(outside, BatchItemError)
    assert "outside the table of 'r'" in outside.message
    assert not isinstance(first, BatchItemError)
    assert not isinstance(last, BatchItemError)


def test_only_a_graph_with_a_table_is_written_with_the_new_version() -> None:
    plain = json.loads(compose([gaussian("g", a=1, c=0, s=1)]).build().model_dump_json())
    assert plain["schema_version"] == "0.1"
    assert "table" not in plain["nodes"][0]
    text = _graph().model_dump_json()
    written = json.loads(text)
    assert written["schema_version"] == "0.2"
    assert set(written["nodes"][0]["table"]) == {"x", "y"}
    assert FitGraph.model_validate_json(text) == _graph()


@pytest.mark.parametrize(
    ("x", "y", "reason"),
    [
        ([0.0, 1.0], [1.0], "2 positions and 1 values"),
        ([0.0], [1.0], "two points or more"),
        ([0.0, np.nan], [1.0, 2.0], "finite"),
        ([0.0, 1.0], [1.0, np.inf], "finite"),
        ([0.0, 2.0, 2.0], [1.0, 1.0, 1.0], "must increase"),
    ],
)
def test_a_table_that_cannot_be_used_is_refused(
    x: list[float],
    y: list[float],
    reason: str,
) -> None:
    with pytest.raises(ValidationError, match=reason):
        ReferenceTable(x=x, y=y)


def test_a_table_belongs_to_a_reference_only() -> None:
    parameters = {name: Parameter(value=1.0) for name in ("amplitude", "shift")}
    with pytest.raises(ValidationError, match="'reference' needs a table"):
        ModelNodeSpec(id="r", model_type="reference", parameters=parameters)
    with pytest.raises(ValidationError, match="'constant' takes no table"):
        ModelNodeSpec(
            id="k",
            model_type="constant",
            parameters={"c": Parameter(value=1.0)},
            table=TABLE,
        )


def test_the_shift_of_two_datasets_is_shared_or_not() -> None:
    """Two scans, each with its own amplitude, and one shift for both through a tie."""
    x = np.linspace(-5.0, 5.0, 80)
    nodes = [
        reference("a", table=TABLE, dataset_index=0, amplitude=1.0, shift=0.0),
        reference(
            "b",
            table=TABLE,
            dataset_index=1,
            amplitude=1.0,
            shift=0.0,
            shift_expr="a.shift",
        ),
    ]
    scans = [MeasurementData(x=x, y=scale * CURVE(x - 0.2)) for scale in (1.5, 0.4)]
    result = fit(compose(nodes).build(), scans)
    values = [result.parameters[key].value for key in ("a.amplitude", "b.amplitude", "a.shift")]
    np.testing.assert_allclose(values, [1.5, 0.4, 0.2], atol=1e-9)
    assert result.parameters["b.shift"].value == result.parameters["a.shift"].value
    assert all(a < b for a, b in pairwise(TABLE.x))


def _with_shared_shift(tables: dict[str, ReferenceTable]) -> FitGraph:
    """One node per table, each with its own amplitude, all with one shift."""
    nodes = [
        ModelNodeSpec(
            id=name,
            model_type="reference",
            table=table,
            parameters={"amplitude": Parameter(value=1.0)},
            shared={"shift": "offset"},
        )
        for name, table in tables.items()
    ]
    return FitGraph(nodes=nodes, parameters={"offset": Parameter(value=0.0)})


def _second_table(half_width: float) -> ReferenceTable:
    x = np.linspace(-half_width, half_width, 121)
    return ReferenceTable(x=x, y=np.exp(-2.0 * (x + 1.5) ** 2))


@pytest.mark.parametrize("solver", ["lm", "nnls", "varpro", "auto"])
def test_graphs_that_differ_in_the_table_only_keep_their_own_curve(solver: str) -> None:
    """Fits of one structure in turn: each answer is the one of its own table."""
    x = np.linspace(-5.0, 5.0, 101)
    for width in (0.5, 1.0, 2.0, 0.5):
        table = ReferenceTable(x=GRID, y=np.exp(-0.5 * (GRID / width) ** 2))
        node = reference("r", table=table, amplitude=1.0, shift=0.0, shift_vary=False)
        y = 3.0 * PchipInterpolator(table.x, table.y)(x)
        result = fit(compose([node]).build(), MeasurementData(x=x, y=y), FitOptions(solver=solver))
        assert result.parameters["r.amplitude"].value == pytest.approx(3.0, abs=1e-9)


@pytest.mark.parametrize("solver", ["lm", "trf", "dogleg", "newton-cg", "auto"])
def test_a_shared_shift_equals_a_tied_one(solver: str) -> None:
    x = np.linspace(-5.0, 5.0, 120)
    tables = {"a": TABLE, "b": _second_table(6.0)}
    noise = np.random.default_rng(11).normal(0.0, 0.01, x.size)
    curves = [PchipInterpolator(t.x, t.y)(x - 0.3) for t in tables.values()]
    data = MeasurementData(
        x=x,
        y=2.0 * curves[0] + 0.7 * curves[1] + noise,
        sigma=np.full(x.size, 0.01),
    )
    tied = compose(
        [
            reference("a", table=tables["a"], amplitude=1.0, shift=0.0),
            reference("b", table=tables["b"], amplitude=1.0, shift=0.0, shift_expr="a.shift"),
        ],
    ).build()
    options = FitOptions(solver=solver)
    one, other = fit(_with_shared_shift(tables), data, options), fit(tied, data, options)
    assert one.success, one.message
    for name, own in [("offset", "a.shift")] + [(f"{n}.amplitude",) * 2 for n in tables]:
        assert one.parameters[name].value == pytest.approx(other.parameters[own].value, rel=1e-9)
        assert one.parameters[name].stderr == pytest.approx(other.parameters[own].stderr, rel=1e-9)


def test_the_short_table_of_a_shared_shift_is_named() -> None:
    """The message names the table that holds the shift, whichever node comes first."""
    x = np.linspace(-5.0, 5.0, 120)
    data = MeasurementData(x=x, y=2.0 * CURVE(x - 0.9))
    for tables in (
        {"long": TABLE, "short": _second_table(5.2)},
        {"short": _second_table(5.2), "long": TABLE},
    ):
        result = fit(_with_shared_shift(tables), data, FitOptions(solver="trf"))
        assert not result.success
        assert result.message.startswith("out_of_table")
        assert "the table of 'short'" in result.message


def test_a_shared_shift_starts_at_the_correlation() -> None:
    """The keyword `align` finds the start of a shift that is a shared parameter."""
    x = np.linspace(-4.0, 4.0, 120)
    data = MeasurementData(x=x, y=2.0 * CURVE(x - 1.6), sigma=np.full(x.size, 0.01))
    graph = _with_shared_shift({"r": TABLE})
    options = FitOptions(solver="trf", budget=Budget(max_nfev=1))
    [start] = fit_batch(graph, [data], options, align="r")
    assert not isinstance(start, BatchItemError)
    assert start.parameters["offset"].value == pytest.approx(1.6, abs=0.02)
    assert start.parameters["r.amplitude"].value == pytest.approx(2.0, abs=0.05)
