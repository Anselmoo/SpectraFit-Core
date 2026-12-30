"""Constant data, a missing ``sigma`` and a dataset without a model give no misleading result."""

from __future__ import annotations

import numpy as np
import pytest
from spectrafit_core import FitGraph, FitOptions, MeasurementData, ModelNodeSpec, Parameter, fit

X = np.linspace(-5.0, 5.0, 101)


def _peak(amplitude: Parameter, dataset_index: int | None = None) -> FitGraph:
    extra = {} if dataset_index is None else {"dataset_index": dataset_index}
    node = ModelNodeSpec(
        id="p",
        model_type="gaussian",
        parameters={
            "amplitude": amplitude,
            "center": Parameter(value=0.0, min=-1.0, max=1.0),
            "sigma": Parameter(value=1.0, min=0.5, max=2.0),
        },
        **extra,
    )
    return FitGraph(nodes=[node])


LEVELS = [0.1, 0.3, 1.0, 2.0, 1000.0]


@pytest.mark.parametrize("level", LEVELS)
def test_r_squared_of_a_misfit_to_constant_data_is_zero(level: float) -> None:
    graph = _peak(Parameter(value=level, min=0.0, max=2.0 * level))
    result = fit(graph, MeasurementData(x=X, y=np.full_like(X, level)), FitOptions(solver="trf"))
    assert np.max(np.abs(np.asarray(result.best_fit) - level)) > 0.1 * level
    assert result.r_squared == 0.0


@pytest.mark.parametrize("level", LEVELS)
def test_r_squared_of_an_exact_fit_to_constant_data_is_one(level: float) -> None:
    node = ModelNodeSpec(id="c", model_type="constant", parameters={"c": Parameter(value=0.5)})
    result = fit(FitGraph(nodes=[node]), MeasurementData(x=X, y=np.full_like(X, level)))
    assert result.r_squared == 1.0


@pytest.mark.parametrize("solver", ["lm", "trf", "varpro"])
@pytest.mark.parametrize("tolerance", [1e-12, 1e-8, 1e-4])
def test_a_loose_tolerance_does_not_turn_a_right_fit_into_a_misfit(
    solver: str,
    tolerance: float,
) -> None:
    """A peak on constant data goes to zero and the background meets them, whatever the tolerance."""
    graph = _peak(Parameter(value=0.5))
    graph.nodes.append(
        ModelNodeSpec(id="c", model_type="constant", parameters={"c": Parameter(value=1.0)}),
    )
    data = MeasurementData(x=X, y=np.full_like(X, 3.0))
    result = fit(graph, data, FitOptions(solver=solver, tolerance=tolerance))
    assert np.max(np.abs(np.asarray(result.best_fit) - 3.0)) < 3e-6
    assert result.r_squared == 1.0


def test_a_loose_tolerance_does_not_turn_a_misfit_into_a_right_fit() -> None:
    graph = _peak(Parameter(value=1.0, min=0.0, max=2.0))
    data = MeasurementData(x=X, y=np.ones_like(X))
    assert fit(graph, data, FitOptions(solver="trf", tolerance=0.1)).r_squared == 0.0


def test_data_of_zeros_are_met_by_the_curve_zero_only() -> None:
    """Zeros have no rounding, so any other curve misses them, however small it is."""
    zeros = MeasurementData(x=X, y=np.zeros_like(X))
    exact = fit(_peak(Parameter(value=0.5, min=0.0, max=2.0)), zeros)
    assert (exact.rss, exact.r_squared) == (0.0, 1.0)
    node = ModelNodeSpec(id="c", model_type="constant", parameters={"c": Parameter(value=0.5)})
    line = fit(FitGraph(nodes=[node]), zeros)
    assert line.rss < 1e-30
    assert line.r_squared == (1.0 if line.rss == 0.0 else 0.0)


def test_r_squared_of_almost_constant_data_keeps_its_definition() -> None:
    y = 1.0 + np.random.default_rng(0).normal(0.0, 1e-6, X.size)
    graph = _peak(Parameter(value=1.0, min=0.0, max=2.0))
    result = fit(graph, MeasurementData(x=X, y=y), FitOptions(solver="trf"))
    assert result.r_squared == pytest.approx(1.0 - result.rss / np.sum((y - y.mean()) ** 2))


@pytest.mark.parametrize("level", LEVELS)
def test_a_lost_peak_on_constant_data_is_no_success(level: float) -> None:
    cap = 0.005 * level
    graph = _peak(Parameter(value=0.5 * cap, min=0.0, max=cap))
    result = fit(graph, MeasurementData(x=X, y=np.full_like(X, level)), FitOptions(solver="trf"))
    assert not result.success
    assert result.message.startswith("degenerate_fit")


@pytest.mark.parametrize("unit", [1e-3, 1.0, 1e4])
def test_explain_gives_no_verdict_without_sigma(unit: float) -> None:
    rng = np.random.default_rng(1)
    y = unit * (5.0 * np.exp(-0.5 * X**2) + rng.normal(0.0, 0.05, X.size))
    result = fit(_peak(Parameter(value=4.0 * unit)), MeasurementData(x=X, y=y))
    assert result.noise_model == "scale_from_residuals"
    assert "No goodness-of-fit verdict" in result.explain()


def test_explain_keeps_its_verdict_with_sigma() -> None:
    y = 5.0 * np.exp(-0.5 * X**2) + np.random.default_rng(1).normal(0.0, 0.05, X.size)
    data = MeasurementData(x=X, y=y, sigma=np.full_like(X, 0.05))
    assert "good fit" in fit(_peak(Parameter(value=4.0)), data).explain()


@pytest.mark.parametrize("dataset_index", [0, None])
def test_a_dataset_without_a_model_is_named_in_a_warning(dataset_index: int | None) -> None:
    rng = np.random.default_rng(2)
    peak = 5.0 * np.exp(-0.5 * X**2) + rng.normal(0.0, 0.05, X.size)
    second = 7.0 + rng.normal(0.0, 0.05, X.size)
    data = [MeasurementData(x=X, y=peak), MeasurementData(x=X, y=second)]
    result = fit(_peak(Parameter(value=4.0), dataset_index=dataset_index), data)
    named = [w.message for w in result.warnings if w.kind == "dataset_without_model"]
    if dataset_index is None:  # a node without an index describes every dataset
        assert not named
    else:
        assert len(named) == 1
        assert "dataset 1" in named[0]


def test_every_dataset_without_a_model_is_named_in_one_warning() -> None:
    data = [MeasurementData(x=X, y=np.exp(-0.5 * X**2) + level) for level in (0.0, 0.1, 0.2)]
    result = fit(_peak(Parameter(value=0.9), dataset_index=1), data)
    named = [w for w in result.warnings if w.kind == "dataset_without_model"]
    assert len(named) == 1
    assert named[0].message.startswith("datasets 0, 2 have no model")
    assert named[0].parameters == ()
