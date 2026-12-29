r"""``FitResult.iterations``: one record per accepted step of a Levenberg-Marquardt solve.

The records are checked against the histories, against the count of evaluations, and against the rule
of Nielsen for the damping, which ties $\lambda$, $\rho$ and the rejected trials of a record to the
$\lambda$ of the next one.
"""

from __future__ import annotations

import json
import math
from itertools import pairwise
from typing import Any, Literal

import numpy as np
import pytest
from spectrafit_core import (
    Budget,
    ExprEdge,
    FitGraph,
    FitOptions,
    FitResult,
    IterationRecord,
    MeasurementData,
    ModelNodeSpec,
    ModelType,
    Parameter,
    fit,
)

LM_FAMILY = ("lm", "trf", "geodesic")
FIELDS = {"cost", "gradient_norm", "step_norm", "lambda", "rho", "rejected_trials"}


def _peak(center: float = 2.5, sigma: float = 0.4) -> tuple[FitGraph, MeasurementData]:
    """A Gaussian and a start far enough from it that trials fail."""
    x = np.linspace(-5.0, 5.0, 120)
    y = 3.0 * np.exp(-0.5 * ((x - 0.4) / 0.8) ** 2)
    y += np.random.default_rng(0).normal(0, 0.02, x.size)
    start = {
        "amplitude": Parameter(value=1.0),
        "center": Parameter(value=center),
        "sigma": Parameter(value=sigma),
    }
    node = ModelNodeSpec(id="p", model_type=ModelType.GAUSSIAN, parameters=start)
    return FitGraph(nodes=[node]), MeasurementData(x=x.tolist(), y=y.tolist())


@pytest.mark.parametrize("solver", LM_FAMILY)
def test_one_record_per_accepted_step_that_starts_at_its_entry(solver: str) -> None:
    """Record ``i`` holds the cost and gradient before step ``i + 1`` with their bits."""
    graph, data = _peak()
    result = fit(graph, data, FitOptions(solver=solver))
    steps = result.iterations
    assert len(steps) == result.n_iter >= 3
    assert [s.cost for s in steps] == result.cost_history[: len(steps)]
    assert [s.gradient_norm for s in steps] == result.gradient_norm_history[: len(steps)]
    points = pairwise(result.params_history)
    for step, (before, after) in zip(steps, points, strict=True):
        assert step.step_norm == pytest.approx(math.dist(before, after), rel=1e-9)


def test_auto_records_where_it_takes_a_solver_of_the_family() -> None:
    """A tie between two nonlinear parameters keeps ``auto`` from variable projection."""
    graph, data = _peak(center=1.0, sigma=1.0)
    tie = ExprEdge(target_node="p", target_param="sigma", expression="p.center + 0.4")
    tied = FitGraph(nodes=graph.nodes, expr_edges=[tie])
    result = fit(tied, data, FitOptions(solver="auto"))
    assert len(result.iterations) == result.n_iter >= 1


@pytest.mark.parametrize("noise_scale", ["common", "per_dataset"])
def test_several_datasets_record_the_last_round(
    noise_scale: Literal["common", "per_dataset"],
) -> None:
    """A noise scale for each dataset is found in rounds, and the counts are those of the last."""
    graph, data = _peak(center=1.0, sigma=1.0)
    assert data.x is not None
    noisy = np.asarray(data.y) + np.random.default_rng(1).normal(0, 0.1, len(data.y))
    second = MeasurementData(x=data.x, y=noisy.tolist())
    result = fit(graph, [data, second], FitOptions(solver="lm", noise_scale=noise_scale))
    assert len(result.iterations) == result.n_iter == len(result.cost_history) - 1


@pytest.mark.parametrize("center", [2.5, 1.8, -1.5])
def test_the_records_follow_the_rule_of_the_damping(center: float) -> None:
    r"""Each $\lambda$ follows from the record before: $\lambda' = \lambda\,\max(1/3, 1 - (2\rho-1)^3)\,2^{k(k+1)/2}$.

    There $k$ is the number of rejected trials before the next accepted one. Every trial of the plain
    method costs one evaluation, beside the one at the start.
    """
    graph, data = _peak(center)
    result = fit(graph, data, FitOptions(solver="lm"))
    steps = result.iterations
    for now, then in pairwise(steps):
        k = then.rejected_trials
        fall = max(1 / 3, 1 - (2 * now.rho - 1) ** 3)
        assert then.lambda_ == pytest.approx(now.lambda_ * fall * 2 ** (k * (k + 1) / 2), rel=1e-12)
    trials = sum(1 + s.rejected_trials for s in steps)
    assert result.n_func_evals is not None
    assert trials + 1 <= result.n_func_evals <= trials + 2


def test_a_start_far_off_records_rejected_trials() -> None:
    """The three starts above are not all free of rejections, so the count is put to the test."""
    counts = [
        sum(s.rejected_trials for s in fit(*_peak(c), FitOptions(solver="lm")).iterations)
        for c in (2.5, 1.8, -1.5)
    ]
    assert max(counts) >= 2


def test_a_linear_fit_has_a_gain_ratio_of_one() -> None:
    r"""The linear model of a line is exact, so $\rho = 1$."""
    x = [0.0, 1.0, 2.0, 3.0, 4.0]
    start = {"slope": Parameter(value=0.0), "intercept": Parameter(value=0.0)}
    graph = FitGraph(nodes=[ModelNodeSpec(id="l", model_type="linear", parameters=start)])
    data = MeasurementData(x=x, y=[1.0, 2.9, 5.2, 6.8, 9.1])
    result = fit(graph, data, FitOptions(solver="lm"))
    assert result.iterations[0].rho == pytest.approx(1.0, rel=1e-9)


@pytest.mark.parametrize("solver", ["dogleg", "newton-cg", "varpro", "lm-legacy"])
def test_other_solvers_leave_the_field_out(solver: str) -> None:
    """No records, and no key in the JSON."""
    graph, data = _peak(center=0.0, sigma=1.0)
    result = fit(graph, data, FitOptions(solver=solver))
    assert result.iterations == []
    assert "iterations" not in json.loads(result.model_dump_json())


@pytest.mark.parametrize("options", [{"solver": "irls"}, {"solver": "global", "seed": 3}])
def test_a_fit_of_several_solves_records_the_one_of_its_history(options: dict[str, Any]) -> None:
    """The final pass, or the refinement behind the result."""
    graph, data = _peak(center=1.0, sigma=1.0)
    for parameter in graph.nodes[0].parameters.values():
        parameter.min, parameter.max = -6.0, 6.0
    result = fit(graph, data, FitOptions(**options))
    assert len(result.iterations) == len(result.cost_history) - 1 == result.n_iter
    assert [s.cost for s in result.iterations] == result.cost_history[:-1]


def test_a_budget_of_two_steps_gives_two_records() -> None:
    """The records end where the run ends."""
    result = fit(*_peak(), FitOptions(solver="lm", budget=Budget(max_iter=2)))
    assert len(result.iterations) == result.n_iter == 2


def test_the_record_is_read_and_written_by_its_wire_names() -> None:
    """``lambda`` is a keyword in Python, so only the attribute has another name."""
    text = fit(*_peak(), FitOptions(solver="lm")).model_dump_json()
    rows = json.loads(text)["iterations"]
    assert all(row.keys() == FIELDS for row in rows)
    again = FitResult.model_validate_json(text)
    assert [s.model_dump(mode="json") for s in again.iterations] == rows
    assert math.isnan(IterationRecord.model_validate({**rows[0], "rho": None}).rho)
    with pytest.raises(ValueError, match="rejected_trials"):
        IterationRecord.model_validate({**rows[0], "rejected_trials": -1})


def test_a_stored_result_without_the_field_is_read() -> None:
    """Results of earlier versions have no records."""
    raw = json.loads(fit(*_peak(), FitOptions(solver="lm")).model_dump_json())
    del raw["iterations"]
    assert FitResult.model_validate(raw).iterations == []
