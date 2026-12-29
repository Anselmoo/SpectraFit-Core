r"""Fits of data with correlated noise, `MeasurementData(noise=BandedNoise(...))`.

The reference is generalised least squares in NumPy and SciPy: residuals multiplied by the inverse of the dense Cholesky
factor of $\Sigma$, minimised by `scipy.optimize.least_squares` with derivatives written here, and the covariance
$(J^\mathsf{T} \Sigma^{-1} J)^{-1}$ at the solution.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
import pytest
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import least_squares
from scipy.stats import norm
from spectrafit_core import (
    BandedNoise,
    FitGraph,
    FitOptions,
    FitResult,
    MeasurementData,
    SpecError,
    bands,
    describe,
    fit,
    fit_fast,
)
from spectrafit_core.batch import BatchItemError, fit_batch
from spectrafit_core.compose import gaussian
from spectrafit_core.multistart import fit_multistart

Array = npt.NDArray[np.float64]

_X: Array = np.linspace(-5.0, 4.9, 100)
_NAMES = ("g.amplitude", "g.center", "g.sigma")
_START = (1.2, 0.2, 0.8)
_FIXTURE = Path(__file__).parents[2] / "parity" / "fixtures" / "banded_smoothing_cov.json"


def _graph() -> FitGraph:
    amplitude, center, sigma = _START
    return FitGraph(nodes=[gaussian("g", amplitude=amplitude, center=center, sigma=sigma)])


def _covariance(n: int = _X.size) -> Array:
    """Noise that varies from point to point, with the correlations 0.6 and 0.2 to the next two."""
    sigma = 0.05 * (1.0 + 0.5 * np.sin(0.7 * np.arange(n)))
    correlation = np.eye(n)
    for distance, rho in ((1, 0.6), (2, 0.2)):
        correlation += rho * (np.eye(n, k=distance) + np.eye(n, k=-distance))
    return correlation * np.outer(sigma, sigma)


def _noise(covariance: Array, bandwidth: int = 2) -> BandedNoise:
    diagonals = [np.diag(covariance, -d) for d in range(bandwidth + 1)]
    return BandedNoise(bandwidth=bandwidth, diagonals=diagonals)


def _curve(theta: Array, x: Array) -> Array:
    return theta[0] * np.exp(-0.5 * ((x - theta[1]) / theta[2]) ** 2)


def _derivatives(theta: Array, x: Array) -> Array:
    z = (x - theta[1]) / theta[2]
    shape = np.exp(-0.5 * z**2)
    slope = theta[0] * shape * z / theta[2]
    return np.column_stack([shape, slope, slope * z])


def _spectrum(seed: int, covariance: Array) -> Array:
    normal = np.random.default_rng(seed).normal(size=_X.size)
    return _curve(np.array([1.0, 0.0, 0.6]), _X) + np.linalg.cholesky(covariance) @ normal


class Reference(NamedTuple):
    """The generalised least-squares fit."""

    theta: Array
    stderr: Array
    chi2: float


def _reference(x: Array, y: Array, covariance: Array) -> Reference:
    factor = np.linalg.cholesky(covariance)

    def whiten(rows: Array) -> Array:
        return solve_triangular(factor, rows, lower=True)

    found = least_squares(
        lambda theta: whiten(_curve(theta, x) - y),
        _START,
        jac=lambda theta: whiten(_derivatives(theta, x)),
        method="lm",
        xtol=1e-14,
        ftol=1e-14,
        gtol=1e-14,
    )
    jacobian, residual = _derivatives(found.x, x), _curve(found.x, x) - y
    dense = cho_factor(covariance)
    normal = jacobian.T @ cho_solve(dense, jacobian)
    return Reference(
        found.x,
        np.sqrt(np.diag(np.linalg.inv(normal))),
        float(residual @ cho_solve(dense, residual)),
    )


def _assert_is(result: FitResult, wanted: Reference) -> None:
    """Values to a millionth of a standard error's order, errors and chi2 to 1e-6."""
    assert result.success, result.message
    values = np.array([result.parameters[name].value for name in _NAMES])
    errors = np.array([result.parameters[name].stderr for name in _NAMES], dtype=float)
    assert np.all(abs(values - wanted.theta) <= 1e-3 * wanted.stderr)
    np.testing.assert_allclose(errors, wanted.stderr, rtol=1e-5)
    assert result.chi2 == pytest.approx(wanted.chi2, rel=1e-6)
    assert result.noise_model == "banded"


def test_every_entry_point_finds_the_generalised_least_squares_fit() -> None:
    """`fit`, `fit_fast`, `fit_batch` and `fit_multistart` give the fit SciPy finds, and the same numbers."""
    covariance = _covariance()
    spectra = [_spectrum(seed, covariance) for seed in (1, 2)]
    data = [MeasurementData(x=_X, y=y, noise=_noise(covariance)) for y in spectra]
    single = [fit(_graph(), one) for one in data]
    for result, y in zip(single, spectra, strict=True):
        _assert_is(result, _reference(_X, y, covariance))
    fast, _ = fit_fast(_graph(), data[0])
    many = fit_batch(_graph(), data)
    started = fit_multistart(_graph(), [_START, (0.9, -0.1, 0.5)], data[0]).rows
    for other, wanted in ((fast, single[0]), (many[0], single[0]), (many[1], single[1])):
        assert isinstance(other, FitResult)
        assert other.parameters == wanted.parameters
        assert (other.chi2, other.kappa_lower_bound) == (wanted.chi2, wanted.kappa_lower_bound)
    for row in started:
        assert isinstance(row, FitResult)
        _assert_is(row, _reference(_X, spectra[0], covariance))


@pytest.mark.parametrize("solver", ["lm", "trf"])
def test_the_statistics_are_those_of_the_whitened_residuals(solver: str) -> None:
    """chi2 of the whitened residuals of the returned curve, the points less the parameters, and the noise model."""
    covariance = _covariance()
    y = _spectrum(3, covariance)
    data = MeasurementData(x=_X, y=y, noise=_noise(covariance))
    result = fit(_graph(), data, FitOptions(solver=solver, return_jacobian=True))
    whitened = np.linalg.solve(np.linalg.cholesky(covariance), np.array(result.best_fit) - y)
    assert result.chi2 == pytest.approx(float(whitened @ whitened), rel=1e-12)
    assert result.dof == _X.size - 3
    assert result.reduced_chi2 == result.chi2 / result.dof
    assert result.aic == pytest.approx(result.chi2 + 6)
    assert result.residual_variance is None
    assert (result.noise_model, result.bandwidth) == ("banded", 2)
    assert result.kappa_lower_bound is not None
    deviation = np.sqrt(np.diag(covariance))
    kappa = np.linalg.cond(covariance / np.outer(deviation, deviation))
    # A bound from below, that a few steps bring to within a tenth.
    assert 0.9 * kappa <= result.kappa_lower_bound <= kappa * (1 + 1e-12)
    rows = np.array(result.jacobian)
    np.testing.assert_allclose(rows.T @ rows @ np.array(result.covariance), np.eye(3), atol=1e-8)
    assert FitResult.model_validate_json(result.model_dump_json()) == result
    plain = fit(_graph(), MeasurementData(x=_X, y=y, sigma=deviation))
    assert "bandwidth" not in plain.model_dump()
    assert "kappa_lower_bound" not in json.loads(plain.model_dump_json())


def _digest(value: object, state: int = 0xCBF29CE484222325) -> int:
    """FNV-1a over the bits of every number in ``value``, with the names of the fields."""
    match value:
        case bool() | None | str():
            raw = repr(value).encode()
        case int() | float():
            raw = np.float64(value).tobytes()
        case dict():
            for name, entry in value.items():
                state = _digest(entry, _digest(name, state))
            return state
        case list() | tuple():
            for entry in value:
                state = _digest(entry, state)
            return state
        case _:
            raise TypeError(type(value))
    for byte in raw:
        state = ((state ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return state


@pytest.mark.parametrize("solver", ["lm", "trf", "auto", "varpro", "irls", "global"])
def test_a_bandwidth_of_zero_is_sigma(solver: str) -> None:
    """The variances alone give the result of ``sigma`` in every bit, with every solver."""
    sigma = 0.03 + 0.01 * (np.arange(_X.size) % 7) / 3
    y = _spectrum(4, _covariance())
    options = FitOptions(solver=solver, seed=1 if solver == "global" else None)
    noise = BandedNoise(bandwidth=0, diagonals=[sigma**2])
    given = fit(_graph(), MeasurementData(x=_X, y=y, sigma=sigma), options)
    banded = fit(_graph(), MeasurementData(x=_X, y=y, noise=noise), options)
    assert _digest(banded.model_dump(mode="json")) == _digest(given.model_dump(mode="json"))
    assert banded.noise_model == "known_sigma"
    noise.diagonals[0][30] *= 1 + 1e-9
    moved = fit(_graph(), MeasurementData(x=_X, y=y, noise=noise), options)
    assert _digest(moved.model_dump(mode="json")) != _digest(given.model_dump(mode="json"))


@pytest.mark.parametrize("solver", ["varpro", "irls", "global"])
def test_a_solver_without_correlated_noise_refuses_it(solver: str) -> None:
    """The refusal is typed, and `describe` knows it without the data."""
    covariance = _covariance()
    data = MeasurementData(x=_X, y=_spectrum(1, covariance), noise=_noise(covariance))
    options = FitOptions(solver=solver, seed=1 if solver == "global" else None)
    with pytest.raises(SpecError, match="does not support correlated noise") as refused:
        fit(_graph(), data, options)
    assert refused.value.kind == "unsupported_by_solver"
    [problem] = describe(_graph(), [_X.size], has_noise=True, options=options).problems
    assert problem.message in str(refused.value)


@pytest.mark.parametrize(
    "search",
    [{"de_update": "generational"}, {"de_refine_top_k": 2}, {"de_init": [list(_START)] * 4}],
    ids=["generational", "minima", "population"],
)
def test_an_option_of_the_search_does_not_let_correlated_noise_in(search: dict[str, Any]) -> None:
    """`global` refuses the noise with each option, and a bandwidth of 0 is `sigma` for each."""
    covariance = _covariance()
    y = _spectrum(1, covariance)
    options = FitOptions(solver="global", seed=1, **search)
    with pytest.raises(SpecError, match="does not support correlated noise") as refused:
        fit(_graph(), MeasurementData(x=_X, y=y, noise=_noise(covariance)), options)
    assert refused.value.kind == "unsupported_by_solver"
    variances = BandedNoise(bandwidth=0, diagonals=[np.full(_X.size, 0.04) ** 2])
    banded = fit(_graph(), MeasurementData(x=_X, y=y, noise=variances), options)
    given = fit(_graph(), MeasurementData(x=_X, y=y, sigma=np.full(_X.size, 0.04)), options)
    assert _digest(banded.model_dump(mode="json")) == _digest(given.model_dump(mode="json"))


@pytest.mark.parametrize("solver", ["lm", "lm-legacy", "trf", "geodesic", "dogleg", "newton-cg"])
def test_a_solver_that_takes_correlated_noise(solver: str) -> None:
    """The others find the same fit, and `auto` takes one of them."""
    covariance = _covariance()
    y = _spectrum(1, covariance)
    data = MeasurementData(x=_X, y=y, noise=_noise(covariance))
    _assert_is(fit(_graph(), data, FitOptions(solver=solver)), _reference(_X, y, covariance))
    options = FitOptions(solver="auto")
    plan = describe(_graph(), [_X.size], has_noise=True, options=options)
    assert (plan.solver, plan.noise_model, plan.problems) == ("trf", "banded", ())
    assert "correlated" in (plan.solver_reason or "")
    assert fit(_graph(), data, options) == fit(_graph(), data, FitOptions(solver="trf"))


def test_describe_checks_the_flags_of_the_noise() -> None:
    """One entry per dataset, no dataset with both, and none with neither beside one with noise."""
    with pytest.raises(SpecError, match="has_noise has 1 entries"):
        describe(_graph(), [50, 50], has_noise=[True])
    [both] = describe(_graph(), [50], has_sigma=True, has_noise=True).problems
    assert "exclude" in both.message
    [bare] = describe(_graph(), [50, 50], has_noise=[True, False]).problems
    assert "neither sigma nor noise" in bare.message
    plan = describe(_graph(), [50, 50], has_noise=[True, False], has_sigma=[False, True])
    assert plan.noise_model == "banded"


def test_masked_points_and_several_datasets() -> None:
    """The covariance of the points used, one block per dataset, also across a gap."""
    covariance = _covariance()
    first, second = _spectrum(5, covariance), _spectrum(6, np.diag(np.full(_X.size, 0.01)))
    mask = np.isin(np.arange(_X.size), [0, 7, 48, *range(60, 70)])
    masked = np.where(mask, 1e9, first)
    data = [
        MeasurementData(x=_X, y=masked, noise=_noise(covariance), mask=mask.tolist()),
        MeasurementData(x=_X, y=second, sigma=np.full(_X.size, 0.1)),
    ]
    kept = np.flatnonzero(~mask)
    whole = np.zeros((kept.size + _X.size,) * 2)
    whole[: kept.size, : kept.size] = covariance[np.ix_(kept, kept)]
    whole[kept.size :, kept.size :] = np.diag(np.full(_X.size, 0.01))
    result = fit(_graph(), data)
    joined = np.concatenate([_X[kept], _X]), np.concatenate([first[kept], second])
    _assert_is(result, _reference(*joined, whole))
    assert result.n_points_used == kept.size + _X.size


@pytest.mark.parametrize("pair_kappa", [1e10, 1e13])
def test_an_ill_conditioned_covariance(pair_kappa: float) -> None:
    r"""Pairs with the correlation $(\kappa - 1)/(\kappa + 1)$ have the condition number $\kappa$."""
    rho = (pair_kappa - 1) / (pair_kappa + 1)
    noise = BandedNoise(
        bandwidth=1,
        diagonals=[np.full(_X.size, 0.0025), 0.0025 * rho * (np.arange(_X.size - 1) % 2 == 0)],
    )
    shared = np.repeat(np.random.default_rng(7).normal(size=_X.size // 2), 2)
    y = _curve(np.array([1.0, 0.0, 0.6]), _X) + 0.05 * shared
    data = MeasurementData(x=_X, y=y, noise=noise)
    if pair_kappa > 1e12:
        with pytest.raises(SpecError, match="ill-conditioned") as refused:
            fit(_graph(), data)
        assert refused.value.kind == "ill_conditioned"
        return
    result = fit(_graph(), data)
    assert result.success
    assert [warning.kind for warning in result.warnings] == ["noise_ill_conditioned"]
    assert result.kappa_lower_bound == pytest.approx(pair_kappa, rel=1e-3)


def test_smoothed_data_are_refused() -> None:
    """The covariance that smoothing with a width of 5 points leaves is singular to double precision."""
    noise = BandedNoise.model_validate(json.loads(_FIXTURE.read_text(encoding="utf-8"))["noise"])
    n = len(noise.diagonals[0])
    data = MeasurementData(x=_X[:n], y=_curve(np.array(_START), _X[:n]), noise=noise)
    with pytest.raises(SpecError) as refused:
        fit(_graph(), data)
    assert refused.value.kind in {"not_positive_definite", "ill_conditioned"}
    outcome = fit_batch(_graph(), [data])[0]
    assert isinstance(outcome, BatchItemError)


def test_different_precision_alone_is_no_ill_condition() -> None:
    """Points whose errors span four decades have a correlation matrix of a small condition number."""
    n = _X.size
    sigma = np.geomspace(1e-3, 10.0, n)
    diagonals = [sigma**2, 0.3 * sigma[1:] * sigma[:-1]]
    y = _curve(np.array([1.0, 0.0, 0.6]), _X)
    data = MeasurementData(x=_X, y=y, noise=BandedNoise(bandwidth=1, diagonals=diagonals))
    result = fit(_graph(), data)
    assert result.warnings == []
    assert result.kappa_lower_bound is not None
    # 1 +- 0.6 cos(pi / (n + 1)) are the extreme eigenvalues.
    edge = 0.6 * math.cos(math.pi / (n + 1))
    kappa = (1 + edge) / (1 - edge)
    assert 0.9 * kappa <= result.kappa_lower_bound <= kappa * (1 + 1e-12)


def test_bands_take_the_noise_as_known() -> None:
    """The confidence band has the normal quantile, and a prediction band needs the error of the new points."""
    covariance = _covariance()
    y = _spectrum(8, covariance)
    result = fit(_graph(), MeasurementData(x=_X, y=y, noise=_noise(covariance)))
    wanted = _reference(_X, y, covariance)
    jacobian = _derivatives(wanted.theta, _X)
    normal = jacobian.T @ cho_solve(cho_factor(covariance), jacobian)
    error = np.sqrt(np.einsum("ij,jk,ik->i", jacobian, np.linalg.inv(normal), jacobian))
    band = bands(_graph(), result, _X, level=0.6827)
    np.testing.assert_allclose(band.sigma_f, error, rtol=1e-4, atol=1e-12)
    assert band.quantile == "normal"
    assert band.factor == pytest.approx(norm.ppf(0.5 + 0.6827 / 2), rel=1e-9)
    assert band.sigma_prediction is None
    assert bands(_graph(), result, _X, sigma=0.05).sigma_prediction is not None


def test_leverages_and_counts_are_refused() -> None:
    """Both rest on independent points."""
    covariance = _covariance()
    y = _spectrum(1, covariance)
    data = MeasurementData(x=_X, y=y, noise=_noise(covariance))
    with pytest.raises(SpecError, match="return_leverage") as leverage:
        fit(_graph(), data, FitOptions(return_leverage=True))
    counts = MeasurementData(x=_X, y=np.round(100 * abs(y)), noise=_noise(covariance))
    with pytest.raises(SpecError, match="noise") as poisson:
        fit(_graph(), counts, FitOptions(objective="poisson"))
    assert (leverage.value.kind, poisson.value.kind) == ("invalid_option", "invalid_option")
