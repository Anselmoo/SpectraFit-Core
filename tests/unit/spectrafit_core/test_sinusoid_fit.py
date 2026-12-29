r"""Fits of a sine wave: a start near $\omega$ finds it, a start further off finds another minimum."""

from __future__ import annotations

import numpy as np
import pytest
from spectrafit_core import FitResult, MeasurementData, compose, constant, fit, sinusoid

_TRUTH = {"wave.amplitude": 1.2, "wave.omega": 3.1, "wave.phase": 0.4, "base.c": 0.5}


def _fit(omega: float) -> FitResult:
    x = np.linspace(0.0, 10.0, 400)
    noise = np.random.default_rng(20261222).normal(0.0, 0.02, x.size)
    y = 0.5 + 1.2 * np.sin(3.1 * x + 0.4) + noise
    graph = compose(
        [sinusoid("wave", amplitude=1.0, omega=omega, phase=0.0), constant("base", c=0.0)],
    ).build()
    return fit(graph, MeasurementData(x=x, y=y))


def _stderr(result: FitResult, key: str) -> float:
    stderr = result.params[key].stderr
    assert stderr is not None
    return stderr


def _within_three_errors(result: FitResult) -> bool:
    return all(
        abs(result.params[key].value - value) <= 3.0 * _stderr(result, key)
        for key, value in _TRUTH.items()
    )


def test_a_start_near_the_frequency_recovers_all_four_parameters() -> None:
    result = _fit(3.0)
    assert result.success
    assert all(0.0 < _stderr(result, key) < 0.02 for key in _TRUTH)
    assert _within_three_errors(result)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="the misfit has other minima over omega; start closer",
)
def test_a_start_far_from_the_frequency_does_not_recover_it() -> None:
    assert _within_three_errors(_fit(1.5))


def test_a_start_far_from_the_frequency_ends_in_another_minimum() -> None:
    result = _fit(1.5)
    assert abs(result.params["wave.omega"].value - 3.1) > 0.2
