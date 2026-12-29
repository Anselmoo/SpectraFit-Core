r"""With measurement errors, the statistics of a fit do not depend on the solver.

With ``sigma`` on every dataset $\chi^2 = \sum_i ((\hat{y}_i - y_i)/\sigma_i)^2$,
$\mathrm{AIC} = \chi^2 + 2k$ and $\mathrm{BIC} = \chi^2 + k \ln n$, whichever
solver found the parameters. ``irls`` weights the points by its robust loss as
well; those weights are not measurement errors and stay out of the statistics.
Without ``sigma`` the deviance is $n \ln(\mathrm{rss}/n)$, from every solver too.
"""

from __future__ import annotations

import math

import numpy as np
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

_N = 61
_BOUNDS = {"amplitude": (0.1, 20.0), "center": (-3.0, 3.0), "sigma": (0.1, 4.0)}
_START = {"amplitude": 3.0, "center": 0.4, "sigma": 1.2}


def _graph(values: dict[str, float], *, vary: bool = True) -> FitGraph:
    return FitGraph(
        nodes=[
            ModelNodeSpec(
                id="g",
                model_type=ModelType.GAUSSIAN,
                parameters={
                    name: Parameter(value=value, min=lo, max=hi, vary=vary)
                    for name, value in values.items()
                    for lo, hi in [_BOUNDS[name]]
                },
            ),
        ],
    )


def _data(*, outliers: bool = False, sigma: bool = True) -> MeasurementData:
    """A noisy Gaussian with $\\sigma_i$ between 0.05 and 0.15."""
    x = np.linspace(-5.0, 5.0, _N)
    errors = 0.05 + 0.1 * np.abs(np.sin(x))
    rng = np.random.default_rng(11)
    y = 4.0 * np.exp(-0.5 * x**2) + rng.normal(0.0, errors)
    if outliers:
        y[[8, 30, 50]] += [2.0, -1.5, 2.5]
    return MeasurementData(
        x=x.tolist(),
        y=y.tolist(),
        sigma=errors.tolist() if sigma else None,
    )


def _fit(data: MeasurementData, solver: str, start: dict[str, float] = _START) -> FitResult:
    seed = {"seed": 5} if solver == "global" else {}
    options = FitOptions(solver=solver, max_iterations=500, tolerance=1e-12, **seed)
    result = fit(_graph(start), data, options)
    assert result.success, f"{solver}: {result.message}"
    return result


@pytest.mark.parametrize("solver", ["trf", "varpro", "global"])
def test_aic_without_sigma_is_the_same_from_every_solver(solver: str) -> None:
    """The linear parameters of ``varpro`` count, and its deviance is that of ``lm``."""
    data = _data(sigma=False)
    reference, result = _fit(data, "lm"), _fit(data, solver)
    assert result.noise_model == reference.noise_model == "scale_from_residuals"
    for name in ("aic", "bic", "chi2", "reduced_chi2"):
        assert getattr(result, name) == pytest.approx(getattr(reference, name), rel=1e-8), name
    assert result.aic == pytest.approx(_N * math.log(result.rss / _N) + 2 * 3, rel=1e-12)
    assert result.bic - result.aic == pytest.approx(3 * (math.log(_N) - 2), rel=1e-9)


@pytest.mark.parametrize("solver", ["trf", "varpro", "global"])
def test_aic_with_sigma_is_the_same_from_every_solver(solver: str) -> None:
    """The same data and errors give the same statistics as ``lm``."""
    data = _data()
    reference, result = _fit(data, "lm"), _fit(data, solver)
    assert result.noise_model == reference.noise_model == "known_sigma"
    for name in ("aic", "bic", "chi2", "reduced_chi2"):
        assert getattr(result, name) == pytest.approx(getattr(reference, name), rel=1e-8), name


def test_irls_statistics_use_caller_sigma_not_robust_weights() -> None:
    """``irls`` reports what ``lm`` reports at the same parameters and errors."""
    data = _data(outliers=True)
    robust = _fit(data, "irls:bisquare")
    values = {name: robust.parameters[f"g.{name}"].value for name in _START}
    held = fit(_graph(values, vary=False), data, FitOptions(solver="lm"))

    assert robust.noise_model == "known_sigma"
    assert robust.chi2 == pytest.approx(held.chi2, rel=1e-12)
    assert robust.rss == pytest.approx(held.rss, rel=1e-12)
    assert robust.r_squared == pytest.approx(held.r_squared, rel=1e-12)
    # `held` has no free parameter, so its AIC is the deviance alone.
    assert robust.aic == pytest.approx(held.aic + 2 * 3, rel=1e-12)
    assert robust.bic == pytest.approx(held.bic + 3 * math.log(_N), rel=1e-12)
    assert robust.reduced_chi2 == pytest.approx(held.chi2 / (_N - 3), rel=1e-12)


def test_irls_statistics_without_sigma_do_not_use_robust_weights() -> None:
    """Without errors ``irls`` reports the unweighted statistics."""
    data = _data(outliers=True, sigma=False)
    robust = _fit(data, "irls:bisquare")
    rss = float(np.sum((np.array(robust.best_fit) - np.array(data.y)) ** 2))
    assert robust.noise_model == "scale_from_residuals"
    assert robust.chi2 == pytest.approx(rss, rel=1e-12)
    assert robust.aic == pytest.approx(_N * math.log(rss / _N) + 2 * 3, rel=1e-12)
