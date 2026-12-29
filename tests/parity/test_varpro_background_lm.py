r"""``varpro`` and ``auto`` agree with ``lm`` when a background coefficient varies.

A free ``constant`` or ``linear`` node is linear in all its parameters, so
variable projection has to solve it together with the peak amplitudes. Treating
it as an invariant basis column leaves the background at its start.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from spectrafit_core import (
    FitGraph,
    FitOptions,
    FitResult,
    MeasurementData,
    ModelNodeSpec,
    ModelType,
    Parameter,
    fit,
)

Array = npt.NDArray[np.float64]


def _node(node_id: str, model: ModelType, values: dict[str, float]) -> ModelNodeSpec:
    return ModelNodeSpec(
        id=node_id,
        model_type=model,
        parameters={name: Parameter(value=value) for name, value in values.items()},
    )


def _fit(nodes: list[ModelNodeSpec], x: Array, y: Array, solver: str) -> FitResult:
    result = fit(
        FitGraph(nodes=nodes),
        MeasurementData(x=x.tolist(), y=y.tolist()),
        FitOptions(solver=solver, max_iterations=500, tolerance=1e-12),
    )
    assert result.success, f"{solver}: {result.message}"
    return result


def _chi2_gap(got: FitResult, lm: FitResult) -> float:
    return abs(got.chi2 - lm.chi2) / max(1.0, lm.chi2)


@pytest.mark.parametrize("solver", ["varpro", "auto"])
def test_constant_only_recovers_c(solver: str) -> None:
    x = np.linspace(0.0, 1.0, 50)
    y = np.full(50, 0.25)
    nodes = [_node("k0", ModelType.CONSTANT, {"c": 1.0})]
    lm, result = _fit(nodes, x, y, "lm"), _fit(nodes, x, y, solver)
    assert abs(result.parameters["k0.c"].value - 0.25) <= 1e-9
    assert _chi2_gap(result, lm) <= 1e-12


def _peak_on(
    background: ModelType,
    values: dict[str, float],
) -> tuple[list[ModelNodeSpec], Array, Array]:
    x = np.linspace(-8.0, 8.0, 161)
    truth = 3.0 * np.exp(-0.5 * ((x - 1.0) / 1.2) ** 2)
    truth += 0.4 if background is ModelType.CONSTANT else 0.05 * x + 0.4
    y = truth + 0.01 * np.random.default_rng(17).standard_normal(x.size)
    nodes = [
        _node("g", ModelType.GAUSSIAN, {"amplitude": 2.0, "center": 0.5, "sigma": 1.0}),
        _node("bg", background, values),
    ]
    return nodes, x, y


@pytest.mark.parametrize("solver", ["varpro", "auto"])
@pytest.mark.parametrize(
    ("background", "values"),
    [
        (ModelType.CONSTANT, {"c": 0.0}),
        (ModelType.LINEAR, {"slope": 0.0, "intercept": 0.0}),
    ],
    ids=["constant", "linear"],
)
def test_gaussian_plus_background_matches_lm(
    background: ModelType,
    values: dict[str, float],
    solver: str,
) -> None:
    nodes, x, y = _peak_on(background, values)
    lm, result = _fit(nodes, x, y, "lm"), _fit(nodes, x, y, solver)
    for key in (f"bg.{name}" for name in values):
        assert abs(result.parameters[key].value - lm.parameters[key].value) <= 1e-9, key
    assert _chi2_gap(result, lm) <= 1e-12
    for name, start in values.items():
        assert abs(start - lm.parameters[f"bg.{name}"].value) > 1e-9, "a start left in place fails"


@pytest.mark.parametrize("solver", ["varpro", "lm"])
def test_covariance_is_symmetric_and_gives_the_standard_errors(solver: str) -> None:
    result = _fit(*_peak_on(ModelType.LINEAR, {"slope": 0.0, "intercept": 0.0}), solver)
    covariance = np.asarray(result.covariance, dtype=float)
    order = result.covariance_param_order
    assert order is not None
    assert covariance.shape == (5, 5)
    gap = np.abs(covariance - covariance.T)
    assert np.all(gap <= 1e-14 * np.abs(covariance))
    stderr = [result.parameters[key].stderr for key in order]
    assert stderr == np.sqrt(np.diag(covariance)).tolist(), "bit for bit"


@settings(max_examples=256, deadline=None, derandomize=True)
@given(
    peaks=st.integers(1, 3),
    background=st.sampled_from([None, ModelType.CONSTANT, ModelType.LINEAR]),
    seed=st.integers(0, 2**32 - 1),
)
def test_varpro_matches_lm_property(
    peaks: int,
    background: ModelType | None,
    seed: int,
) -> None:
    r"""Parameters to $10^{-6}$ and $\chi^2$ to $10^{-9}$, relative; the covariance to $10^{-4}$.

    Each entry of the covariance is measured against $\sqrt{C_{aa} C_{bb}}$, and the
    diagonal is the square of the reported standard errors.

    The data carry noise, so $\chi^2$ stays away from 0, and every true value
    is away from 0, so a relative bound on it has a meaning.
    """
    rng = np.random.default_rng(seed)
    x = np.linspace(-9.0, 12.0, 211)
    y = 0.01 * rng.standard_normal(x.size)
    nodes = []
    for i, base in enumerate((-5.0, 2.0, 8.0)[:peaks]):
        a = rng.uniform(1.0, 4.0)
        c = base + rng.uniform(-0.5, 0.5)
        s = rng.uniform(0.5, 1.0)
        y += a * np.exp(-0.5 * ((x - c) / s) ** 2)
        start = {"amplitude": 0.8 * a, "center": c + 0.2, "sigma": 1.15 * s}
        nodes.append(_node(f"g{i}", ModelType.GAUSSIAN, start))
    intercept = rng.choice([-1.0, 1.0]) * rng.uniform(0.3, 1.0)
    match background:
        case ModelType.CONSTANT:
            y += intercept
            nodes.append(_node("bg", background, {"c": 0.0}))
        case ModelType.LINEAR:
            slope = rng.choice([-1.0, 1.0]) * rng.uniform(0.03, 0.1)
            y += slope * x + intercept
            nodes.append(_node("bg", background, {"slope": 0.0, "intercept": 0.0}))

    lm, result = _fit(nodes, x, y, "lm"), _fit(nodes, x, y, "varpro")
    for key, reference in lm.parameters.items():
        assert result.parameters[key].value == pytest.approx(reference.value, rel=1e-6), key
    assert result.chi2 == pytest.approx(lm.chi2, rel=1e-9)
    assert result.covariance_param_order == lm.covariance_param_order
    got, want = (np.asarray(r.covariance, dtype=float) for r in (result, lm))
    size = np.sqrt(np.diag(want))
    np.testing.assert_allclose(
        got / np.outer(size, size),
        want / np.outer(size, size),
        rtol=0,
        atol=1e-4,
    )
    stderr = [result.parameters[key].stderr for key in result.covariance_param_order or ()]
    np.testing.assert_allclose(np.diag(got), np.square(np.asarray(stderr, dtype=float)), rtol=1e-14)
