"""A tied parameter's stderr is propagated through its tie.

Through the public ``fit`` and through raw ``_core``: an identity tie reports
exactly its source's standard error, with ``stderr_method`` set to
``"delta_method_analytic"``; a free parameter has no ``stderr_method``. A
tied parameter without a standard error states why in ``stderr_reason``.
"""

from __future__ import annotations

import json
from typing import Literal

import numpy as np
import pytest
from spectrafit_core import (
    ExprEdge,
    FitGraph,
    FitOptions,
    MeasurementData,
    ModelNodeSpec,
    Parameter,
    _core,
    fit,
)

TieMode = Literal["expr_edge", "param_expr"]


def _problem(tie: TieMode) -> tuple[FitGraph, MeasurementData]:
    rng = np.random.default_rng(20261211)
    x = np.linspace(-6.0, 6.0, 180)
    y = 3.0 * np.exp(-0.5 * ((x + 1.8) / 0.7) ** 2) + 2.0 * np.exp(-0.5 * ((x - 1.8) / 0.7) ** 2)
    y = y + rng.normal(scale=0.02, size=x.size)
    tied_sigma = (
        Parameter(value=0.6, expr="p0.sigma") if tie == "param_expr" else Parameter(value=0.6)
    )
    graph = FitGraph(
        nodes=[
            ModelNodeSpec(
                id="p0",
                model_type="gaussian",
                parameters={
                    "amplitude": Parameter(value=3.0),
                    "center": Parameter(value=-1.8),
                    "sigma": Parameter(value=0.6),
                },
            ),
            ModelNodeSpec(
                id="p1",
                model_type="gaussian",
                parameters={
                    "amplitude": Parameter(value=2.0),
                    "center": Parameter(value=1.8),
                    "sigma": tied_sigma,
                },
            ),
        ],
        expr_edges=[ExprEdge(target_node="p1", target_param="sigma", expression="p0.sigma")]
        if tie == "expr_edge"
        else [],
    )
    return graph, MeasurementData(x=x, y=y)


@pytest.mark.parametrize("tie", ["expr_edge", "param_expr"])
def test_tied_stderr_equals_target_through_fit(tie: TieMode) -> None:
    """Both tie surfaces report the source's stderr exactly through ``fit``.

    The tie ``p1.sigma = p0.sigma`` has gradient 1, so its delta-method stderr
    equals that of ``p0.sigma`` bit for bit; only the tied parameter carries
    ``stderr_method = "delta_method_analytic"``.
    """
    graph, data = _problem(tie)
    result = fit(graph, data, FitOptions(solver="lm", max_iterations=200))
    assert result.success
    tied, target = result.parameters["p1.sigma"], result.parameters["p0.sigma"]
    assert tied.stderr is not None
    assert tied.stderr == target.stderr
    assert tied.stderr_method == "delta_method_analytic"
    assert target.stderr_method is None


def test_tied_stderr_through_raw_core() -> None:
    """The raw ``_core.fit`` JSON carries the same propagated stderr.

    A free parameter omits ``stderr_method`` from the wire payload instead of
    sending ``null``.
    """
    graph, data = _problem("expr_edge")
    raw = json.loads(
        _core.fit(
            graph.model_dump_json(),
            data.model_dump_json(),
            FitOptions(solver="lm").model_dump_json(),
        ),
    )
    tied, target = raw["parameters"]["p1.sigma"], raw["parameters"]["p0.sigma"]
    assert tied["stderr"] == target["stderr"]
    assert tied["stderr_method"] == "delta_method_analytic"
    assert "stderr_method" not in target


def test_tie_on_source_at_bound_states_reason_through_fit() -> None:
    """A tie on a source that ends on a bound has no stderr and says why.

    ``p0.sigma`` is boxed in ``[0.3, 0.5]`` while the data's width is 0.8, so
    it ends on its upper bound with ``stderr_reason = "at_bound"``; the tie
    ``p1.sigma = p0.sigma`` then reports ``"tied_source_without_stderr"`` and
    no ``stderr_method``.
    """
    rng = np.random.default_rng(20261211)
    x = np.linspace(-6.0, 6.0, 240)
    y = 3.0 * np.exp(-0.5 * ((x + 1.8) / 0.8) ** 2) + 2.0 * np.exp(-0.5 * ((x - 1.8) / 0.8) ** 2)
    y = y + rng.normal(scale=0.01, size=x.size)
    graph = FitGraph(
        nodes=[
            ModelNodeSpec(
                id="p0",
                model_type="gaussian",
                parameters={
                    "amplitude": Parameter(value=3.0),
                    "center": Parameter(value=-1.8),
                    "sigma": Parameter(value=0.4, min=0.3, max=0.5),
                },
            ),
            ModelNodeSpec(
                id="p1",
                model_type="gaussian",
                parameters={
                    "amplitude": Parameter(value=2.0),
                    "center": Parameter(value=1.8),
                    "sigma": Parameter(value=0.4, expr="p0.sigma"),
                },
            ),
        ],
    )
    result = fit(graph, MeasurementData(x=x, y=y), FitOptions(solver="lm", max_iterations=400))
    assert result.success
    source, tied = result.parameters["p0.sigma"], result.parameters["p1.sigma"]
    assert source.at_bound == "upper"
    assert source.stderr_reason == "at_bound"
    assert tied.stderr is None
    assert tied.stderr_method is None
    assert tied.stderr_reason == "tied_source_without_stderr"
