r"""A nonlinear tie enters the covariance through the chain rule.

Peak ``b`` has the width $s_b = s_a^2 + 0.25$ or $s_b = \sqrt{s_a^2 + 0.25}$. With $\sigma$ on every point the
covariance is $(J_w^\mathsf{T} J_w)^{-1}$ over the free parameters, where $J$
holds $\partial f/\partial s_a$ including
$(\partial s_b/\partial s_a)\,\partial f/\partial s_b$.
It is compared with central differences of the model written in numpy, step
$\epsilon^{1/3}\max(|\theta|, 1)$, and with the forward-difference Jacobian of
``FitOptions(jacobian="finite_difference")``, both to $10^{-6}$ of
$\sqrt{C_{ii} C_{jj}}$. The differences are good to $10^{-10}$ and
$10^{-7}$ here, so both bounds can be met.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
import numpy.typing as npt
import pytest
from spectrafit_core import (
    ExprEdge,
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

_X = np.linspace(-6.0, 6.0, 201)
_NOISE_SD = 0.02
_FREE = ["a.amplitude", "a.center", "a.sigma", "b.amplitude", "b.center"]

type _Width = Callable[[float], float]
"""The width of peak ``b`` as a function of that of peak ``a``."""

_TIES: dict[str, _Width] = {
    "a.sigma * a.sigma + 0.25": lambda s: s * s + 0.25,
    "a.sigma ^ 2 + 0.25": lambda s: s * s + 0.25,
    "sqrt(a.sigma^2 + 0.25)": lambda s: float(np.sqrt(s * s + 0.25)),
    "(a.sigma ** 2 + 0.25) ** 0.5": lambda s: float(np.sqrt(s * s + 0.25)),
}


def _model(theta: Array, width: _Width) -> Array:
    a1, c1, s1, a2, c2 = theta
    s2 = width(float(s1))
    return a1 * np.exp(-0.5 * ((_X - c1) / s1) ** 2) + a2 * np.exp(-0.5 * ((_X - c2) / s2) ** 2)


def _peak(node_id: str, amplitude: float, center: float, sigma: float) -> ModelNodeSpec:
    return ModelNodeSpec(
        id=node_id,
        model_type=ModelType.GAUSSIAN,
        parameters={
            "amplitude": Parameter(value=amplitude),
            "center": Parameter(value=center),
            "sigma": Parameter(value=sigma),
        },
    )


def _fit(jacobian: Literal["analytic", "finite_difference"], expression: str) -> FitResult:
    graph = FitGraph(
        nodes=[_peak("a", 2.5, -1.4, 0.8), _peak("b", 1.5, 1.4, 1.0)],
        expr_edges=[
            ExprEdge(target_node="b", target_param="sigma", expression=expression),
        ],
    )
    truth = np.array([3.0, -1.5, 0.9, 2.0, 1.5])
    y = _model(truth, _TIES[expression]) + _NOISE_SD * np.random.default_rng(5).standard_normal(
        _X.size,
    )
    data = MeasurementData(x=_X.tolist(), y=y.tolist(), sigma=[_NOISE_SD] * _X.size)
    result = fit(graph, data, FitOptions(solver="lm", tolerance=1e-12, jacobian=jacobian))
    assert result.success, result.message
    assert result.covariance_param_order == _FREE
    return result


def _central(theta: Array, width: _Width) -> Array:
    columns = []
    for i in range(theta.size):
        step = np.zeros(theta.size)
        step[i] = np.cbrt(np.finfo(float).eps) * max(abs(theta[i]), 1.0)
        up = _model(theta + step, width)
        down = _model(theta - step, width)
        columns.append((up - down) / (2.0 * step[i]))
    jw = np.column_stack(columns) / _NOISE_SD
    return np.linalg.inv(jw.T @ jw)


def _worst(got: Array, want: Array) -> float:
    scale = np.sqrt(np.outer(np.diag(want), np.diag(want)))
    return float(np.max(np.abs(got - want) / scale))


@pytest.mark.parametrize("expression", _TIES)
def test_covariance_of_a_tied_width_matches_central_differences(expression: str) -> None:
    result = _fit("analytic", expression)
    theta = np.array([result.parameters[k].value for k in _FREE])
    got = np.array(result.covariance, dtype=float)
    assert _worst(got, _central(theta, _TIES[expression])) <= 1e-6
    width_b = result.parameters["b.sigma"].value
    assert _worst(got, _central(theta, lambda _: width_b)) > 1e-2


@pytest.mark.parametrize("expression", _TIES)
def test_chain_rule_covariance_equals_the_finite_difference_one(expression: str) -> None:
    exact = np.array(_fit("analytic", expression).covariance, dtype=float)
    differenced = np.array(_fit("finite_difference", expression).covariance, dtype=float)
    assert _worst(exact, differenced) <= 1e-6
