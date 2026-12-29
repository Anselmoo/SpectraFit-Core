r"""The ``parameter_poorly_determined`` warning through the Python boundary.

A peak whose centre is held 4.5 units outside the data reaches them with a tail of at most
$4\times 10^{-5}$ of its height. The height then has a finite standard error far above the range of
the data, and the warning names it in ``parameters``. A background whose true value is 0
has a standard error above its value in many draws and is never named.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from pydantic import ValidationError
from spectrafit_core import (
    ExprEdge,
    FitGraph,
    FitOptions,
    FitResult,
    MeasurementData,
    ModelNodeSpec,
    ResultWarning,
    compose,
    constant,
    fit,
    fit_fast,
    gaussian,
    linear,
)
from spectrafit_core.batch import fit_batch
from spectrafit_core.multistart import fit_multistart

KIND = "parameter_poorly_determined"
NOISE = 0.02


def _data(seed: int = 3, origin: float = 0.0, slope: float = 0.0) -> MeasurementData:
    """Gaussian of height 2 and width 0.8 at 0 on 121 points, with noise."""
    x = np.linspace(-5.0, 5.0, 121)
    noise = NOISE * np.random.default_rng(seed).standard_normal(x.size)
    y = 2.0 * np.exp(-(x**2) / (2.0 * 0.8**2)) + slope * x + noise
    return MeasurementData(x=x + origin, y=y, sigma=np.full(x.size, NOISE))


def _peak(origin: float = 0.0) -> ModelNodeSpec:
    return gaussian("p", amplitude=1.8, center=origin + 0.1, sigma=0.9)


def _far_graph() -> FitGraph:
    far = gaussian("q", amplitude=1.0, center=9.5, sigma=1.0, center_vary=False, sigma_vary=False)
    return compose([_peak(), far]).build()


def _named(result: FitResult) -> list[tuple[str, ...]]:
    return [w.parameters for w in result.warnings if w.kind == KIND]


@pytest.mark.parametrize(
    "solver",
    ["lm", "trf", "geodesic", "dogleg", "newton-cg", "lm-legacy", "irls", "varpro", "auto"],
)
def test_the_height_of_a_far_peak_is_named(solver: str) -> None:
    result = fit(_far_graph(), _data(), FitOptions(solver=solver))
    assert _named(result) == [("q.amplitude",)], result.warnings
    assert result.success
    stderr = result.parameters["q.amplitude"].stderr
    assert stderr is not None
    assert stderr > np.ptp(_data().y)


def test_every_entry_point_carries_the_warning() -> None:
    options = FitOptions(solver="lm")
    start = [[1.8, 0.1, 0.9, 1.0]]
    results = [
        fit_fast(_far_graph(), _data(), options)[0],
        *fit_batch(_far_graph(), [_data(), _data(4)], options),
        *fit_multistart(_far_graph(), start, _data(), options).rows,
    ]
    assert len(results) == 4
    for result in results:
        assert isinstance(result, FitResult)
        assert _named(result) == [("q.amplitude",)]


@pytest.mark.parametrize("solver", ["lm", "varpro"])
def test_a_parameter_that_is_zero_is_not_named(solver: str) -> None:
    second = gaussian(
        "b",
        amplitude=0.2,
        center=2.5,
        sigma=0.8,
        center_vary=False,
        sigma_vary=False,
    )
    above_value = 0
    for background in (constant("b", c=0.1), linear("b", slope=0.05, intercept=0.1), second):
        graph = compose([_peak(), background]).build()
        for seed in range(30):
            result = fit(graph, _data(seed), FitOptions(solver=solver))
            assert result.warnings == [], result.warnings
            values = [p for k, p in result.parameters.items() if k[0] == "b" and p.stderr]
            above_value += any((p.stderr or 0.0) > abs(p.value) for p in values)
    assert above_value > 45, "half of the draws would be named by a size equal to the value"


def test_a_line_far_from_the_origin_is_named_by_its_intercept() -> None:
    """The intercept is the value at $x = 0$, 7100 units away from the data."""
    graph = compose([_peak(7100.0), linear("b", slope=0.05, intercept=0.1)]).build()
    near = compose([_peak(), linear("b", slope=0.05, intercept=0.1)]).build()
    assert fit(near, _data(slope=0.1), FitOptions(solver="lm")).warnings == []
    result = fit(graph, _data(origin=7100.0, slope=0.1), FitOptions(solver="lm"))
    assert _named(result) == [("b.intercept",)], result.warnings
    assert "with b.slope" in result.warnings[0].message


def test_the_source_of_a_tie_is_named_and_the_tied_parameter_is_not() -> None:
    far = gaussian("q", amplitude=1.0, center=9.5, sigma=1.0, center_vary=False, sigma_vary=False)
    tied = far.model_copy(update={"id": "r"})
    edge = ExprEdge(target_node="r", target_param="amplitude", expression="2 * q.amplitude")
    graph = FitGraph(nodes=[_peak(), far, tied], expr_edges=[edge])
    result = fit(graph, _data(), FitOptions(solver="lm"))
    assert result.parameters["r.amplitude"].stderr is not None
    assert _named(result) == [("q.amplitude",)]


def test_the_existing_kinds_list_their_parameters() -> None:
    dead = compose([_peak(), gaussian("b", amplitude=1.0, center=1000.0, sigma=1.0)]).build()
    result = fit(dead, _data(), FitOptions(solver="lm"))
    assert [(w.kind, w.parameters) for w in result.warnings] == [
        ("parameter_unidentified", ("b.amplitude", "b.center", "b.sigma")),
    ]
    bounded = compose([gaussian("p", amplitude=1.0, center=0.1, sigma=0.9, amplitude_max=1.5)])
    result = fit(bounded.build(), _data(), FitOptions(solver="trf"))
    assert ("parameter_at_bound", ("p.amplitude",)) in [
        (w.kind, w.parameters) for w in result.warnings
    ]


def test_the_field_is_optional_and_survives_a_round_trip() -> None:
    assert ResultWarning(kind="dof_clamped", message="m").parameters == ()
    stored = json.dumps({"kind": KIND, "message": "m"})
    assert ResultWarning.model_validate_json(stored).parameters == ()
    warning = ResultWarning(kind=KIND, message="m", parameters=("a.center", "b.sigma"))
    assert ResultWarning.model_validate_json(warning.model_dump_json()) == warning
    with pytest.raises(ValidationError):
        ResultWarning.model_validate({"kind": KIND, "message": "m", "parameters": [1]})
    result = fit(_far_graph(), _data(), FitOptions(solver="lm"))
    assert FitResult.model_validate_json(result.model_dump_json()).warnings == result.warnings
