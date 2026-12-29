"""A joint fit is a success only if its curve describes each dataset."""

from __future__ import annotations

import numpy as np
import pytest
from spectrafit_core import FitGraph, FitOptions, FitResult, MeasurementData, fit
from spectrafit_core.compose import gaussian

X = np.linspace(-10.0, 10.0, 200)


def _peak(height: float) -> np.ndarray:
    return height * np.exp(-0.5 * X**2)


def _fit(second: np.ndarray, *, center: float, solver: str) -> FitResult:
    """Fit a noisy peak and ``second``, each with a peak of its own; that of ``second`` starts at ``center``."""
    noise = 0.05 * np.random.default_rng(0).normal(size=X.size)
    nodes = [
        gaussian("a", amplitude=4.0, center=0.3, sigma=1.2).model_copy(update={"dataset_index": 0}),
        gaussian("b", amplitude=4.0, center=center, sigma=1.2).model_copy(
            update={"dataset_index": 1},
        ),
    ]
    data = [MeasurementData(x=X, y=_peak(5.0) + noise), MeasurementData(x=X, y=second)]
    return fit(FitGraph(nodes=nodes), data, FitOptions(solver=solver))


@pytest.mark.parametrize("solver", ["auto", "lm", "trf"])
def test_a_peak_lost_in_one_dataset_is_named(solver: str) -> None:
    result = _fit(_peak(3.0), center=60.0, solver=solver)
    assert not result.success
    assert result.message.startswith("lost_dataset (dataset 1: r2=")


@pytest.mark.parametrize("solver", ["auto", "lm", "trf"])
@pytest.mark.parametrize("level", [0.0, 1.0, 3.7])
def test_a_dataset_at_one_level_is_not_lost(level: float, solver: str) -> None:
    result = _fit(np.full_like(X, level), center=0.3, solver=solver)
    assert result.success, result.message
