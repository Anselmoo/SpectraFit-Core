r"""The global search minimises the weighted sum that ``lm`` minimises.

A single peak is fitted to data with two. The larger one has large errors, so
$\sum_i (r_i/\sigma_i)^2$ is smallest at the small peak and $\sum_i r_i^2$ at the
large one. The refinement after the search is local: it cannot leave a peak
the search has chosen.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest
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

_X = np.linspace(-6.0, 6.0, 121)
_LARGE, _SMALL = -3.0, 3.0
_SIGMA = np.where(_X < 0.0, 5.0, 0.05)


def _peak(amplitude: float, center: float, sigma: float) -> Array:
    return amplitude * np.exp(-0.5 * ((_X - center) / sigma) ** 2)


_Y = (
    _peak(4.0, _LARGE, 0.6)
    + _peak(1.0, _SMALL, 0.6)
    + 0.02 * np.random.default_rng(3).standard_normal(_X.size)
)


def _graph(center: float) -> FitGraph:
    parameters = {
        "amplitude": Parameter(value=2.0, min=0.1, max=10.0),
        "center": Parameter(value=center, min=-5.0, max=5.0),
        "sigma": Parameter(value=0.7, min=0.2, max=2.0),
    }
    node = ModelNodeSpec(id="g", model_type=ModelType.GAUSSIAN, parameters=parameters)
    return FitGraph(nodes=[node])


def _fit(solver: str, center: float, sigma: Array | None) -> FitResult:
    data = MeasurementData(
        x=_X.tolist(),
        y=_Y.tolist(),
        sigma=None if sigma is None else sigma.tolist(),
    )
    seed = {"seed": 1} if solver == "global" else {}
    result = fit(_graph(center), data, FitOptions(solver=solver, tolerance=1e-12, **seed))
    assert result.success, result.message
    return result


@pytest.mark.parametrize(("sigma", "found"), [(_SIGMA, _SMALL), (None, _LARGE)])
def test_the_search_finds_the_minimum_of_the_weighted_sum(
    sigma: Array | None,
    found: float,
) -> None:
    """Started at the other peak, where ``lm`` stays."""
    result = _fit("global", -found, sigma)
    assert result.parameters["g.center"].value == pytest.approx(found, abs=0.1)
    stayed = _fit("lm", -found, sigma)
    assert stayed.parameters["g.center"].value == pytest.approx(-found, abs=0.5)
    assert stayed.chi2 > result.chi2


def test_the_cost_at_the_returned_point_is_that_of_lm() -> None:
    result = _fit("global", _LARGE, _SIGMA)
    a, c, s = (result.parameters[f"g.{k}"].value for k in ("amplitude", "center", "sigma"))
    weighted = float(np.sum(((_Y - _peak(a, c, s)) / _SIGMA) ** 2))
    assert result.chi2 == pytest.approx(weighted, rel=1e-12, abs=0.0)
    assert result.chi2 == pytest.approx(_fit("lm", _SMALL, _SIGMA).chi2, rel=1e-12, abs=0.0)


def test_two_datasets_with_a_scoped_node_and_a_tie_have_the_cost_of_lm() -> None:
    """A search over two datasets returns the weighted sum of both, calculated here with numpy.

    ``own`` adds its peak to the second dataset only, at a distance from ``both`` that a tie sets.
    Every start is at the wrong place.
    """
    rng = np.random.default_rng(5)
    noise = (np.where(_X < 0.0, 0.2, 0.02), np.full(_X.size, 0.05))
    ys = [
        _peak(3.0, -1.0, 0.7) + noise[0] * rng.standard_normal(_X.size),
        _peak(3.0, -1.0, 0.7) + _peak(1.5, 1.5, 0.4) + noise[1] * rng.standard_normal(_X.size),
    ]

    def fitted(solver: str, center: float) -> FitResult:
        both = _graph(center).nodes[0].model_copy(update={"id": "both"})
        own = ModelNodeSpec(
            id="own",
            model_type=ModelType.GAUSSIAN,
            dataset_index=1,
            parameters={
                "amplitude": Parameter(value=0.5, min=0.1, max=10.0),
                "center": Parameter(value=0.0, expr="both.center + 2.5"),
                "sigma": Parameter(value=1.0, min=0.2, max=2.0),
            },
        )
        data = [
            MeasurementData(x=_X.tolist(), y=y.tolist(), sigma=s.tolist())
            for y, s in zip(ys, noise, strict=True)
        ]
        seed = {"seed": 1} if solver == "global" else {}
        options = FitOptions(solver=solver, tolerance=1e-12, **seed)
        result = fit(FitGraph(nodes=[both, own]), data, options)
        assert result.success, result.message
        return result

    result = fitted("global", 4.0)
    value = {name: parameter.value for name, parameter in result.parameters.items()}
    assert value["both.center"] == pytest.approx(-1.0, abs=0.05)
    assert value["own.center"] == value["both.center"] + 2.5
    keys = ("amplitude", "center", "sigma")
    both, own = (_peak(*(value[f"{node}.{k}"] for k in keys)) for node in ("both", "own"))
    curves = (both, both + own)
    weighted = sum(
        float(np.sum(((y - curve) / s) ** 2)) for y, curve, s in zip(ys, curves, noise, strict=True)
    )
    assert result.chi2 == pytest.approx(weighted, rel=1e-12, abs=0.0)
    assert result.chi2 == pytest.approx(fitted("lm", -1.2).chi2, rel=1e-12, abs=0.0)
    unscoped = float(np.sum(((ys[0] - both - own) / noise[0]) ** 2))
    assert unscoped > 100.0 * weighted, "the scope of the node has to matter"
