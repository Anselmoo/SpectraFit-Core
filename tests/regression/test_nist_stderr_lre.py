r"""Standard errors reach four certified digits on NIST StRD problems.

$\mathrm{LRE} = -\log_{10}(|\hat{s} - s| / |s|)$ counts the digits of a
standard error $\hat{s}$ that agree with NIST's certified $s$. NIST certifies
11 digits and the fits converge to about $10^{-8}$, so
$\mathrm{LRE} \ge 4$ leaves several digits of room.

Eckerle4 writes its area as $b_1 = A\sigma$. Here $b_1$ is a user tie on a
peak of amplitude 0, which adds nothing to the model, so its standard error is
the delta-method one and needs the amplitude-width cross term of the
covariance.
"""

from __future__ import annotations

import math
from types import ModuleType

import numpy as np
import pytest
from oracles.nist_strd import boxbod, eckerle4, mgh17, misra1a, misra1b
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

_OPTIONS = FitOptions(solver="lm", max_iterations=10_000, tolerance=1e-12)


def _lre(got: float, certified: float) -> float:
    if got == certified:
        return math.inf
    return -math.log10(abs(got - certified) / abs(certified))


def _fit(x: np.ndarray, y: np.ndarray, nodes: list[ModelNodeSpec]) -> FitResult:
    result = fit(FitGraph(nodes=nodes), MeasurementData(x=x.tolist(), y=y.tolist()), _OPTIONS)
    assert result.success, result.message
    return result


def _node(node_id: str, model: ModelType, **values: float) -> ModelNodeSpec:
    return ModelNodeSpec(
        id=node_id,
        model_type=model,
        parameters={name: Parameter(value=value) for name, value in values.items()},
    )


def _two_parameter_case(
    module: ModuleType,
    model: ModelType,
) -> tuple[FitResult, dict[str, tuple[float, float]]]:
    start = module.START2
    node = _node("m", model, amplitude=start["b1"], rate=start["b2"])
    result = _fit(module.X, module.Y, [node])
    certified = module.CERTIFIED
    return result, {"m.amplitude": certified["b1"], "m.rate": certified["b2"]}


def _mgh17_case() -> tuple[FitResult, dict[str, tuple[float, float]]]:
    s = mgh17.START2
    nodes = [
        _node("bg", ModelType.CONSTANT, c=s["b1"]),
        _node(
            "e",
            ModelType.DOUBLE_EXPONENTIAL,
            A1=s["b2"],
            lam1=s["b4"],
            A2=s["b3"],
            lam2=s["b5"],
        ),
    ]
    keys = {"bg.c": "b1", "e.A1": "b2", "e.A2": "b3", "e.lam1": "b4", "e.lam2": "b5"}
    certified = {key: mgh17.CERTIFIED[name] for key, name in keys.items()}
    return _fit(mgh17.X, mgh17.Y, nodes), certified


_CASES = {
    "Misra1a": lambda: _two_parameter_case(misra1a, ModelType.SATURATING_EXPONENTIAL),
    "BoxBOD": lambda: _two_parameter_case(boxbod, ModelType.SATURATING_EXPONENTIAL),
    "Misra1b": lambda: _two_parameter_case(misra1b, ModelType.POWER_SATURATION),
    "MGH17": _mgh17_case,
}


@pytest.mark.parametrize("name", sorted(_CASES))
def test_stderr_log_relative_error_is_at_least_four(name: str) -> None:
    result, certified = _CASES[name]()
    for key, (_, certified_stderr) in certified.items():
        stderr = result.parameters[key].stderr
        assert stderr is not None, key
        assert _lre(stderr, certified_stderr) >= 4.0, (key, stderr, certified_stderr)
        assert _lre(stderr * 1.001, certified_stderr) < 4.0, "the bound must see 0.1 %"


def test_eckerle4_b1_derived_stderr_lre() -> None:
    """The tied area of Eckerle4 has NIST's certified standard deviation."""
    s = eckerle4.START2
    peak = _node(
        "g",
        ModelType.GAUSSIAN,
        amplitude=s["b1"] / s["b2"],
        center=s["b3"],
        sigma=s["b2"],
    )
    area = ModelNodeSpec(
        id="b1",
        model_type=ModelType.GAUSSIAN,
        parameters={
            "amplitude": Parameter(value=0.0, vary=False),
            "center": Parameter(value=0.0, expr="g.amplitude * g.sigma"),
            "sigma": Parameter(value=1.0, vary=False),
        },
    )
    result = _fit(eckerle4.X, eckerle4.Y, [peak, area])
    certified_value, certified_stderr = eckerle4.CERTIFIED["b1"]
    tied = result.parameters["b1.center"]
    assert result.dof == eckerle4.DOF
    assert _lre(tied.value, certified_value) >= 4.0
    assert tied.stderr is not None
    assert _lre(tied.stderr, certified_stderr) >= 4.0, (tied.stderr, certified_stderr)

    order = result.covariance_param_order
    assert order is not None
    assert result.covariance is not None
    cov = np.array(result.covariance, dtype=float)
    ia, i_s = order.index("g.amplitude"), order.index("g.sigma")
    a, sigma = result.parameters["g.amplitude"].value, result.parameters["g.sigma"].value
    without_cross_term = math.sqrt(sigma**2 * cov[ia, ia] + a**2 * cov[i_s, i_s])
    assert _lre(without_cross_term, certified_stderr) < 4.0
