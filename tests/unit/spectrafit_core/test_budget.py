"""Limits of a whole fit: ``FitOptions(budget=Budget(max_iter=..., max_nfev=...))``.

The limits are the reference values here: a count above its limit is wrong whatever the fit.
The evaluations over all passes are not in the result of a fit with several passes, so for
those the tests compare with the counts of one pass.
"""

from __future__ import annotations

import itertools
import json
import warnings

import numpy as np
import pytest
from pydantic import ValidationError
from spectrafit_core import (
    Budget,
    FitGraph,
    FitOptions,
    FitResult,
    MeasurementData,
    SpecError,
    fit,
)
from spectrafit_core.compose import compose, gaussian

GRADIENT = ["lm", "lm-legacy", "trf", "geodesic", "dogleg", "newton-cg", "varpro", "auto"]
SOLVERS = [*GRADIENT, "irls:huber", "irls:bisquare", "irls:cauchy"]
CONVERGED = {
    "converged_gtol",
    "converged_ftol",
    "converged_xtol",
    "converged_at_floor",
    "residuals_zero",
}

TRUTH = ((3.0, -2.5, 0.6), (2.0, 0.3, 0.5), (4.0, 2.6, 0.8))
START = ((2.0, -2.0, 0.9), (1.0, 0.0, 0.9), (2.5, 2.1, 1.1))


def _graph(peaks: tuple[tuple[float, float, float], ...] = START) -> FitGraph:
    nodes = [gaussian(f"g{i}", amplitude=a, center=c, sigma=s) for i, (a, c, s) in enumerate(peaks)]
    return compose(nodes).build()


def _data(points: int = 300, seed: int = 11, scale: float = 1.0) -> MeasurementData:
    x = np.linspace(-6.0, 6.0, points)
    y = sum(a * np.exp(-((x - c) ** 2) / (2.0 * s**2)) for a, c, s in TRUTH)
    y = y + 0.02 * np.random.default_rng(seed).standard_normal(points)
    return MeasurementData(x=x.tolist(), y=(scale * y).tolist())


def _fit(solver: str, budget: Budget | None, **options: object) -> FitResult:
    given = FitOptions.model_validate({"solver": solver, "budget": budget, **options})
    return fit(_graph(), _data(), given)


@pytest.mark.parametrize("solver", ["lm", "trf", "geodesic", "dogleg", "newton-cg"])
def test_two_steps_are_two_steps(solver: str) -> None:
    result = _fit(solver, Budget(max_iter=2))
    assert result.n_iter == 2
    assert result.termination == "budget_exhausted"
    assert result.success is False


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("limit", [1, 2, 3, 7, 12])
def test_evaluations_stay_within_the_limit(solver: str, limit: int) -> None:
    result = _fit(solver, Budget(max_nfev=limit))
    assert result.n_func_evals is not None
    assert 1 <= result.n_func_evals <= limit
    assert result.success is False or result.termination in CONVERGED
    if limit <= 3:
        assert result.termination == "budget_exhausted"
        assert result.success is False


@pytest.mark.parametrize("solver", SOLVERS)
def test_steps_stay_within_the_limit(solver: str) -> None:
    for limit in (1, 2, 3, 5):
        result = _fit(solver, Budget(max_iter=limit))
        assert 0 <= result.n_iter <= limit
    assert _fit(solver, Budget(max_iter=1)).termination == "budget_exhausted"


@pytest.mark.parametrize("solver", GRADIENT)
def test_a_budget_that_is_not_reached_changes_nothing(solver: str) -> None:
    """Except for variable projection, whose unbounded solver cannot be limited.

    That one gives up on these data without a budget, so ``trf`` is the reference there.
    """
    projected = solver in {"varpro", "auto"}
    free = _fit("trf" if projected else solver, None)
    limited = _fit(solver, Budget(max_iter=10_000, max_nfev=100_000))
    assert free.success
    assert limited.success
    if projected:
        for name, p in free.parameters.items():
            assert p.stderr is not None
            # The sign of a width means nothing: the model reads its square.
            value, reference = limited.parameters[name].value, p.value
            if name.endswith("sigma"):
                value, reference = abs(value), abs(reference)
            assert abs(value - reference) <= 1e-4 * p.stderr
    else:
        assert limited == free


@pytest.mark.parametrize("solver", GRADIENT)
def test_more_evaluations_never_give_a_worse_fit(solver: str) -> None:
    """The point a stopped fit returns is the best one it has."""
    costs = [_fit(solver, Budget(max_nfev=n)).chi2 for n in range(1, 25)]
    assert all(b <= a * (1.0 + 1e-12) for a, b in itertools.pairwise(costs))


@pytest.mark.parametrize("solver", ["irls:huber", "irls:bisquare"])
def test_reweighting_passes_share_the_budget(solver: str) -> None:
    """The budget pays for the first pass and one evaluation more, not for each pass."""
    first = _fit("lm", None)
    assert first.n_func_evals is not None
    result = _fit(solver, Budget(max_nfev=first.n_func_evals + 1))
    assert result.termination == "budget_exhausted"
    assert result.success is False
    assert result.n_func_evals == 1
    assert _fit(solver, Budget(max_nfev=100_000)).success


def test_passes_over_noise_levels_share_the_budget() -> None:
    data = [_data(seed=1), _data(seed=2, scale=1.0)]
    options = {"solver": "lm", "noise_scale": "per_dataset"}
    free = fit(_graph(), data, FitOptions.model_validate(options))
    assert free.success
    for limit in (1, 5, 12, 18):
        budget = Budget(max_nfev=limit)
        result = fit(_graph(), data, FitOptions.model_validate({**options, "budget": budget}))
        assert result.n_func_evals is not None
        assert result.n_func_evals <= limit
        assert result.success is False or limit > 10
    small = FitOptions.model_validate({**options, "budget": Budget(max_nfev=3)})
    assert fit(_graph(), data, small).termination == "budget_exhausted"


@pytest.mark.parametrize("limit", [270, 400, 2000])
def test_global_divides_its_budget(limit: int) -> None:
    """Nine free parameters give a population of 135, and half of the budget must pay for it."""
    result = _fit("global", Budget(max_nfev=limit), seed=3)
    assert result.n_func_evals is not None
    assert result.n_de_generations is not None
    search = 135 * (result.n_de_generations + 1)
    assert search <= limit // 2
    assert search + result.n_func_evals <= limit
    again = _fit("global", Budget(max_nfev=limit), seed=3)
    assert again == result


def test_global_limits_each_refinement_to_its_share() -> None:
    """One candidate is refined, in two stages, each on half of what the search left.

    Three peaks on a step converge slowly, so that the share is what stops the stage.
    """
    x = np.linspace(-6.0, 6.0, 200)
    y = (x > 0.0) + 0.01 * np.random.default_rng(5).standard_normal(x.size)
    data = MeasurementData(x=x.tolist(), y=y.tolist())
    peak = {
        "amplitude": {"value": 1.0, "min": 0.0, "max": 10.0},
        "sigma": {"value": 1.0, "min": 0.1, "max": 6.0},
    }
    nodes = [
        {
            "id": f"g{i}",
            "model_type": "gaussian",
            "parameters": {**peak, "center": {"value": 0.1 * i, "min": -6.0, "max": 6.0}},
        }
        for i in range(3)
    ]
    options = FitOptions(solver="global", seed=3, tolerance=1e-12, budget=Budget(max_nfev=270))
    result = fit(FitGraph.model_validate({"nodes": nodes}), data, options)
    assert result.n_de_generations == 0
    assert result.termination == "budget_exhausted"
    assert result.n_func_evals is not None
    # The search took 135 evaluations, and the end point of each stage costs one more.
    assert 2 * (result.n_func_evals + 1) <= 270 - 135


def test_global_refuses_a_budget_below_two_populations() -> None:
    with pytest.raises(SpecError, match="at least 270 evaluations") as refused:
        _fit("global", Budget(max_nfev=269), seed=3)
    assert refused.value.kind == "invalid_option"


def test_global_limits_generations_and_refinement_steps() -> None:
    result = _fit("global", Budget(max_iter=2), seed=3)
    assert result.n_de_generations == 2
    assert result.n_iter <= 2


@pytest.mark.parametrize("field", ["max_iter", "max_nfev"])
def test_a_limit_of_zero_is_refused(field: str) -> None:
    with pytest.raises(ValidationError, match="greater than or equal to 1"):
        Budget.model_validate({field: 0})


def test_options_without_a_budget_are_written_as_before() -> None:
    written = json.loads(FitOptions().model_dump_json())
    assert "budget" not in written
    assert written["schema_version"] == "0.1"
    with_budget = FitOptions(budget=Budget(max_iter=2))
    written = json.loads(with_budget.model_dump_json())
    assert written["budget"] == {"max_iter": 2, "max_nfev": None}
    assert written["schema_version"] == "0.2"
    assert FitOptions.model_validate(written).budget == with_budget.budget


def test_max_iterations_warns_the_caller() -> None:
    with pytest.warns(DeprecationWarning, match="max_iterations is deprecated") as caught:
        options = FitOptions(max_iterations=50)
    assert options.max_iterations == 50
    assert [w.filename for w in caught] == [__file__]


def test_options_that_do_not_set_max_iterations_do_not_warn() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plain = FitOptions(budget=Budget(max_nfev=100))
        FitOptions.model_validate_json(plain.model_dump_json())
        FitOptions.model_validate_json(FitOptions().model_dump_json())
        fit(_graph(), _data(), FitOptions())
