r"""Data that do not fit together or do not fit the graph are refused by every entry point.

The engine gives one typed ``SpecError`` before any solver runs, whatever the
solver: ``dimensionality_mismatch`` when the points have another number of
coordinates than the models read, ``shape_mismatch`` when ``x`` and ``y`` differ
in length. The calls go to ``_core``, past the checks of ``MeasurementData``.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pytest
import spectrafit_core
from spectrafit_core import (
    FitGraph,
    FitOptions,
    MeasurementData,
    ModelNodeSpec,
    ModelType,
    Parameter,
    _core,
)
from spectrafit_core.batch import BatchItemError, fit_batch
from spectrafit_core.exceptions import SpecError
from spectrafit_core.multistart import fit_multistart

if TYPE_CHECKING:
    from collections.abc import Callable

SOLVERS = (
    "lm",
    "lm-legacy",
    "trf",
    "geodesic",
    "dogleg",
    "newton-cg",
    "irls:huber",
    "irls:bisquare",
    "irls:cauchy",
    "global",
    "varpro",
    "auto",
)
ENTRY_POINTS = (
    "fit",
    "fit_arrays",
    "fit_arrays_numpy",
    "fit_arrays_batch",
    "fit_multistart_arrays",
)

LINE = ModelNodeSpec(
    id="g",
    model_type=ModelType.GAUSSIAN,
    parameters={
        "amplitude": Parameter(value=1.8),
        "center": Parameter(value=0.1),
        "sigma": Parameter(value=1.1),
    },
)
MAP = ModelNodeSpec(
    id="h",
    model_type=ModelType.GAUSSIAN2D,
    parameters={
        "amplitude": Parameter(value=1.8),
        "center_x": Parameter(value=0.1),
        "center_y": Parameter(value=0.1),
        "sigma_x": Parameter(value=1.1),
        "sigma_y": Parameter(value=0.9),
    },
)
LINE_VALUES = {"g.amplitude": 2.0, "g.center": 0.0, "g.sigma": 1.0}
MAP_VALUES = {
    "h.amplitude": 2.0,
    "h.center_x": 0.0,
    "h.center_y": 0.0,
    "h.sigma_x": 1.0,
    "h.sigma_y": 1.0,
}


def _points(dims: int, count: int = 64) -> np.ndarray:
    """``count`` points with ``dims`` coordinates, the same in each.

    Returns:
        An array of shape ``(count, dims)``.
    """
    return np.repeat(np.linspace(-3.0, 3.0, count)[:, None], dims, axis=1)


def _heights(x: np.ndarray) -> np.ndarray:
    ripple = 1e-3 * np.sin(7.0 * np.arange(len(x)))
    return 2.0 * np.exp(-0.5 * (x**2).sum(axis=1)) + ripple


def _raw(name: str, node: ModelNodeSpec, x: np.ndarray, solver: str) -> Callable[[], object]:
    """The call of entry point ``name`` of ``_core`` on one dataset."""
    graph = FitGraph(nodes=[node]).model_dump_json()
    options = FitOptions(solver=solver, max_iterations=50, seed=1).model_dump_json()
    y = _heights(x)
    if name == "fit":
        data = json.dumps({"x": x.tolist(), "y": y.tolist()})
        return lambda: _core.fit(graph, data, options)
    call = getattr(_core, name)
    starts = [np.ones((1, len(node.parameters)))] if name == "fit_multistart_arrays" else []
    flat = np.ascontiguousarray(x.reshape(-1))
    return lambda: call(graph, *starts, flat, y, None, [len(y)], x.shape[1], options)


def _refusal(call: Callable[[], object]) -> SpecError:
    with pytest.raises(SpecError) as info:
        call()
    return info.value


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", ENTRY_POINTS)
def test_every_fit_refuses_data_of_another_dimension(name: str, solver: str) -> None:
    for node, model_dims, data_dims in ((LINE, 1, 2), (MAP, 2, 1), (MAP, 2, 3)):
        error = _refusal(_raw(name, node, _points(data_dims), solver))
        assert (error.kind, error.node) == ("dimensionality_mismatch", node.id)
        assert str(error) == (
            f"evaluation error: dimensionality mismatch: dataset 0 has {data_dims} coordinate(s) "
            f"per point but node '{node.id}' has n_dims={model_dims}"
        )


@pytest.mark.parametrize("name", ENTRY_POINTS)
def test_every_fit_takes_data_of_its_own_dimension(name: str) -> None:
    for node, dims in ((LINE, 1), (MAP, 2)):
        _raw(name, node, _points(dims), "trf")()


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize(
    ("points", "entries"),
    [(10, 0), (10, 9), (10, 11), (0, 10), (1, 10)],
)
def test_the_json_fit_refuses_unequal_lengths(solver: str, points: int, entries: int) -> None:
    good = {"x": _points(1).tolist(), "y": _heights(_points(1)).tolist()}
    bad = {"x": _points(1, points).tolist(), "y": [1.0] * entries}
    graph = FitGraph(nodes=[LINE]).model_dump_json()
    options = FitOptions(solver=solver).model_dump_json()
    error = _refusal(lambda: _core.fit(graph, json.dumps([good, bad]), options))
    assert error.kind == "shape_mismatch"
    assert str(error) == (
        f"input error: dataset 1: x has {points} points but y has {entries} entries"
    )


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("field", ["sigma", "mask"])
def test_the_json_fit_names_the_lengths_of_sigma_and_mask(field: str, solver: str) -> None:
    good = {"x": _points(1).tolist(), "y": _heights(_points(1)).tolist()}
    graph = FitGraph(nodes=[LINE]).model_dump_json()
    options = FitOptions(solver=solver, seed=1).model_dump_json()
    value = {"sigma": 1.0, "mask": False}[field]
    for length in (0, 63, 65):
        data = json.dumps([good, {**good, field: [value] * length}])
        error = _refusal(lambda data=data: _core.fit(graph, data, options))
        assert error.kind == f"{field}_length_mismatch"
        for part in ("dataset 1", str(length), "64"):
            assert part in str(error)


def test_one_row_of_coordinates_is_one_point() -> None:
    """``x`` holds one row per point, so ``[[x0, x1, ...]]`` is a single point.

    ``varpro`` used to fit only that point and report a success with a sum of squares of 0.
    """
    x = _points(1)
    data = json.dumps({"x": x.T.tolist(), "y": _heights(x).tolist()})
    options = FitOptions(solver="varpro").model_dump_json()
    error = _refusal(lambda: _core.fit(FitGraph(nodes=[LINE]).model_dump_json(), data, options))
    assert str(error) == "input error: dataset 0: x has 1 points but y has 64 entries"


@pytest.mark.parametrize("name", ["evaluate", "evaluate_components"])
def test_evaluation_refuses_a_grid_for_a_model_of_two_coordinates(name: str) -> None:
    """It used to pair neighbouring values of ``x`` and return half as many points."""
    evaluate = getattr(spectrafit_core, name)
    graph = FitGraph(nodes=[MAP])
    for count in (1, 2, 3, 4):
        data = MeasurementData(x=[0.5] * count, y=[0.0] * count)
        error = _refusal(lambda data=data: evaluate(graph, MAP_VALUES, data))
        assert (error.kind, error.node) == ("dimensionality_mismatch", "h")
    data = MeasurementData(x=[0.0, 1.0], y=[0.0, 0.0])
    evaluate(FitGraph(nodes=[LINE]), LINE_VALUES, data)


@pytest.mark.parametrize("name", ["evaluate", "evaluate_components"])
def test_evaluation_names_a_wrong_graph_before_its_dimension(name: str) -> None:
    parameters = {k: p for k, p in MAP.parameters.items() if k != "sigma_y"}
    graph = FitGraph(nodes=[MAP.model_copy(update={"parameters": parameters})])
    data = MeasurementData(x=[0.0, 1.0], y=[0.0, 0.0])
    evaluate = getattr(spectrafit_core, name)
    assert _refusal(lambda: evaluate(graph, MAP_VALUES, data)).kind == "missing_parameter"


def test_the_public_functions_pass_the_refusal_on() -> None:
    x = _points(2)
    data = MeasurementData(x=x.tolist(), y=_heights(x).tolist())
    graph = FitGraph(nodes=[LINE])
    for call in (
        lambda: spectrafit_core.fit(graph, data),
        lambda: spectrafit_core.fit_fast(graph, data),
        lambda: fit_batch(graph, [data, data]),
        lambda: fit_multistart(graph, np.ones((2, 3)), data),
    ):
        assert _refusal(call).kind == "dimensionality_mismatch"


def test_an_empty_spectrum_of_a_batch_does_not_stop_the_rest() -> None:
    """A spectrum without points is not refused for the whole call."""
    x = _points(1)
    good = MeasurementData(x=x.tolist(), y=_heights(x).tolist())
    outcomes = fit_batch(FitGraph(nodes=[LINE]), [good, MeasurementData(x=[], y=[])])
    assert len(outcomes) == 2
    assert not isinstance(outcomes[0], BatchItemError)
    assert outcomes[0].success
