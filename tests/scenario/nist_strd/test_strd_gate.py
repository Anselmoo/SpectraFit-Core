r"""NIST StRD bar at default options: every audit dataset, every deterministic solver.

The bar: from NIST's START2, every certified parameter value and the
residual sum of squares reach a log relative error (LRE) of at least 6, and every
certified standard error an LRE of at least 4; a NaN LRE fails. The fits run at
default ``FitOptions`` (only the solver is set), so the bar holds for what a user gets
without tuning: the default tolerance (1e-12) and the scale-free MINPACK cosine
``gtol`` test.

``lm``, ``trf`` and ``auto`` are the gate solvers: every dataset but Lanczos1 meets the
bar on them. The other solvers meet it too, except the known misses in
:data:`KNOWN_MISSES`, which are strict xfails (a miss that starts to pass fails the run,
so the list cannot go stale).

Lanczos1 is excluded from the bar (:data:`EXCLUDED`): its certified RSS (1.4e-25) lies
below what double precision can resolve for this problem, so no double-precision
solver reaches RSS LRE 6; MINPACK (``lm-legacy``) reaches about 3 as well. Its
parameters still reach LRE 6, which
:func:`test_lanczos1_parameters_meet_the_bar_although_its_rss_cannot` pins.

Standard errors of the NIST parameters come from the fit's covariance by the delta
method through the dataset's projection onto the NIST parameterization (central
differences, relative step 1e-5).
"""

from __future__ import annotations

import importlib
import math
from types import SimpleNamespace

import numpy as np
import pytest
from _pytest.mark.structures import ParameterSet
from oracles.audit import nist as audit_nist
from spectrafit_core import FitOptions, FitResult, MeasurementData, fit

SOLVERS = ("lm", "trf", "geodesic", "dogleg", "newton-cg", "lm-legacy", "auto")
"""The deterministic solvers held to the bar."""

GATE_SOLVERS = frozenset({"lm", "trf", "auto"})
"""Solvers that must meet the bar on every dataset not in :data:`EXCLUDED`."""

EXCLUDED = {
    "Lanczos1": (
        "certified RSS 1.4e-25 lies below double precision for this problem: no "
        "double-precision solver reaches RSS LRE 6 (MINPACK lm-legacy reaches about 3)"
    ),
}
"""Datasets outside the bar, with the reason."""

KNOWN_MISSES = {
    ("Bennett5", "geodesic"): "runs out of the default evaluation budget (max_iterations 200)",
    ("Bennett5", "newton-cg"): "runs out of the default evaluation budget (max_iterations 200)",
    ("MGH09", "dogleg"): "stops at parameter LRE 5.9, short of 6",
    ("MGH09", "newton-cg"): "stops at parameter LRE 5.9, short of 6",
}
"""Recorded misses of the non-gate solvers, with the reason."""

PARAM_LRE = 6.0
RSS_LRE = 6.0
STDERR_LRE = 4.0
LRE_CAP = 11.0
FD_REL_STEP = 1e-5


def _lre(fitted: float, certified: float) -> float:
    r"""Log relative error, capped at :data:`LRE_CAP`; NaN for a non-finite value.

    Args:
        fitted (float): The value the fit gives.
        certified (float): NIST's certified value (non-zero).

    Returns:
        float: $-\log_{10}(|f - c| / |c|)$, at most :data:`LRE_CAP`.
    """
    if not math.isfinite(fitted):
        return math.nan
    if fitted == certified:
        return LRE_CAP
    return min(LRE_CAP, -math.log10(abs(fitted - certified) / abs(certified)))


def _projected_stderr(recipe: audit_nist._NistRecipe, result: FitResult) -> dict[str, float]:
    """Standard errors of the NIST parameters by the delta method.

    Args:
        recipe (audit_nist._NistRecipe): The dataset's build and projection.
        result (FitResult): The fit.

    Returns:
        dict[str, float]: One standard error per certified parameter (NaN when the
        fit has no covariance or a negative variance).
    """
    names = list(recipe.certified)
    order = result.covariance_param_order
    if result.covariance is None or order is None:
        return dict.fromkeys(names, math.nan)
    cov = np.array(
        [[math.nan if v is None else v for v in row] for row in result.covariance],
        dtype=float,
    )
    values = {key: param.value for key, param in result.params.items()}

    def project(point: dict[str, float]) -> dict[str, float]:
        params = {key: SimpleNamespace(value=value) for key, value in point.items()}
        return recipe.project(SimpleNamespace(params=params))  # ty: ignore[invalid-argument-type]  duck-typed FitResult

    grad = np.zeros((len(names), len(order)))
    for j, key in enumerate(order):
        h = FD_REL_STEP * max(abs(values[key]), 1e-12)
        up = project({**values, key: values[key] + h})
        down = project({**values, key: values[key] - h})
        for i, name in enumerate(names):
            grad[i, j] = (up[name] - down[name]) / (2.0 * h)
    var = np.diag(grad @ cov @ grad.T)
    return {
        name: (math.sqrt(v) if v >= 0.0 else math.nan) for name, v in zip(names, var, strict=True)
    }


def _lres(
    recipe: audit_nist._NistRecipe,
    solver: str,
) -> tuple[dict[str, float], float, dict[str, float]]:
    """Fit one dataset from START2 at default options and return its LREs.

    Args:
        recipe (audit_nist._NistRecipe): The dataset.
        solver (str): The solver.

    Returns:
        tuple[dict[str, float], float, dict[str, float]]: Parameter LREs, the RSS LRE
        and standard-error LREs.
    """
    result = fit(
        recipe.build(recipe.start),
        MeasurementData(x=recipe.x, y=recipe.y),
        FitOptions(solver=solver),
    )
    certified_rss = importlib.import_module(f"oracles.nist_strd.{recipe.name.lower()}").RSS
    rss = float(np.sum(np.asarray(result.residuals) ** 2))
    fitted = recipe.project(result)
    stderr = _projected_stderr(recipe, result)
    params = {name: _lre(fitted[name], value) for name, (value, _) in recipe.certified.items()}
    stderrs = {name: _lre(stderr[name], se) for name, (_, se) in recipe.certified.items()}
    return params, _lre(rss, certified_rss), stderrs


def _cases() -> list[ParameterSet]:
    """One case per (dataset, solver), excluded datasets left out.

    Returns:
        list[ParameterSet]: The cases, known misses marked strict xfail.
    """
    cases = []
    for recipe in audit_nist._RECIPES:
        if recipe.name in EXCLUDED:
            continue
        for solver in SOLVERS:
            miss = KNOWN_MISSES.get((recipe.name, solver))
            assert miss is None or solver not in GATE_SOLVERS
            marks = [pytest.mark.xfail(strict=True, reason=miss)] if miss else []
            cases.append(pytest.param(recipe, solver, id=f"{recipe.name}-{solver}", marks=marks))
    return cases


@pytest.mark.parametrize(("recipe", "solver"), _cases())
def test_start2_meets_the_nist_bar_at_default_options(
    recipe: audit_nist._NistRecipe,
    solver: str,
) -> None:
    """Parameters and RSS reach LRE 6 and standard errors LRE 4 at default options.

    Args:
        recipe (audit_nist._NistRecipe): The dataset.
        solver (str): The solver.
    """
    params, rss, stderrs = _lres(recipe, solver)
    misses = [f"{name} LRE {v:.2f}" for name, v in params.items() if not v >= PARAM_LRE]
    misses += [f"RSS LRE {rss:.2f}"] if not rss >= RSS_LRE else []
    misses += [f"{name} stderr LRE {v:.2f}" for name, v in stderrs.items() if not v >= STDERR_LRE]
    assert not misses, f"{recipe.name}/{solver}: {', '.join(misses)}"


def test_lanczos1_parameters_meet_the_bar_although_its_rss_cannot() -> None:
    """Lanczos1 is excluded for its RSS only: the gate solvers still reach parameter LRE 6."""
    recipe = next(r for r in audit_nist._RECIPES if r.name == "Lanczos1")
    for solver in sorted(GATE_SOLVERS):
        params, rss, _ = _lres(recipe, solver)
        assert min(params.values()) >= PARAM_LRE, (solver, params)
        assert rss < RSS_LRE, (solver, rss)


def test_the_exclusions_and_known_misses_name_real_cases() -> None:
    """Every excluded dataset and known miss names an audit dataset and a held solver."""
    names = {recipe.name for recipe in audit_nist._RECIPES}
    assert set(EXCLUDED) <= names
    for name, solver in KNOWN_MISSES:
        assert name in names
        assert solver in SOLVERS
        assert solver not in GATE_SOLVERS
