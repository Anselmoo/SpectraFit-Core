r"""``solver="geodesic"`` uses at most the evaluations its budget allows.

The budget of a fit is ``max_iterations * (n_free + 1)`` residual evaluations,
and ``FitResult.n_func_evals`` counts them. Geodesic acceleration spends two
evaluations on a step, a probe for the curvature and the trial itself. The
probe used to ignore the budget, so a fit could report more evaluations than
its budget, for example 3 of 2.

Every budget $B = 2, \dots, 20$ is reached by each pair of ``max_iterations``
and $n_\mathrm{free} = B / \mathtt{max\_iterations} - 1 \ge 1$ that gives it.
The model is a sum of Gaussians on one grid, $n_\mathrm{free}$ of whose
parameters are free and start away from the truth; the others are fixed at the
truth. The starts are far enough away that every budget stops some of the fits.
"""

from __future__ import annotations

import numpy as np
import pytest
import spectrafit_core as sfc

BUDGETS = range(2, 21)
#: ``(max_iterations, n_free)`` for every budget, all its factorisations.
SHAPES = [
    (iterations, budget // iterations - 1)
    for budget in BUDGETS
    for iterations in range(1, budget // 2 + 1)
    if budget % iterations == 0
]
#: True ``(amplitude, center, sigma)`` of each peak, and the offset of the starts.
PEAKS = [(3.0 + k % 3, -15.0 + 5.0 * k, 0.8 + 0.1 * (k % 4)) for k in range(7)]
START_OFFSET = (-2.5, 1.5, 1.0)
NAMES = ("amplitude", "center", "sigma")
X = np.linspace(-20.0, 20.0, 401)


def _fit(solver: str, max_iterations: int, n_free: int, *, lower_bound: bool) -> sfc.FitResult:
    """Fit the first ``n_free`` parameters, amplitudes and widths bounded below by 0 on request."""
    y = sum(a * np.exp(-0.5 * ((X - c) / s) ** 2) for a, c, s in PEAKS)
    nodes = []
    for k, truth in enumerate(PEAKS):
        parameters = {}
        for i, (name, value) in enumerate(zip(NAMES, truth, strict=True)):
            free = 3 * k + i < n_free
            lo = 0.0 if lower_bound and name != "center" else -np.inf
            start = value + START_OFFSET[i] if free else value
            parameters[name] = sfc.Parameter(value=start, min=lo, vary=free)
        nodes.append(
            sfc.ModelNodeSpec(id=f"g{k}", model_type=sfc.ModelType.GAUSSIAN, parameters=parameters),
        )
    return sfc.fit(
        sfc.FitGraph(nodes=nodes),
        sfc.MeasurementData(x=X, y=y),
        sfc.FitOptions(solver=solver, max_iterations=max_iterations),
    )


@pytest.mark.parametrize("lower_bound", [False, True], ids=["unbounded", "bounded"])
@pytest.mark.parametrize(("max_iterations", "n_free"), SHAPES)
def test_geodesic_stays_inside_its_budget(
    max_iterations: int,
    n_free: int,
    lower_bound: bool,
) -> None:
    """No fit exceeds its budget, and one that stops on it has used all of it."""
    budget = max_iterations * (n_free + 1)
    result = _fit("geodesic", max_iterations, n_free, lower_bound=lower_bound)
    assert result.n_func_evals is not None
    assert result.n_func_evals <= budget
    if result.termination == "budget_exhausted":
        assert result.n_func_evals == budget


def test_the_budget_really_stops_these_fits() -> None:
    """Every budget from 2 to 20 stops at least one of the fits above."""
    stopped = {
        iterations * (n_free + 1)
        for iterations, n_free in SHAPES
        if _fit("geodesic", iterations, n_free, lower_bound=False).termination == "budget_exhausted"
    }
    assert stopped == set(BUDGETS)


@pytest.mark.parametrize("lower_bound", [False, True], ids=["unbounded", "bounded"])
def test_the_smallest_budget_takes_the_plain_step(lower_bound: bool) -> None:
    """With one evaluation left, the trial is the unaccelerated step.

    ``max_iterations=1`` on one free parameter leaves one evaluation after the
    start: too few for a probe and a trial, so the fit is that of
    ``solver="lm"``, bit for bit, and its step is a useful one.
    """
    geodesic = _fit("geodesic", 1, 1, lower_bound=lower_bound)
    plain = _fit("lm", 1, 1, lower_bound=lower_bound)
    assert geodesic.params_history == plain.params_history
    assert geodesic.cost_history == plain.cost_history
    assert geodesic.cost_history[-1] < geodesic.cost_history[0]
