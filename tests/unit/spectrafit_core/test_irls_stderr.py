"""Standard errors of ``irls`` fits without sigma, against Huber's covariance.

Without sigma, an ``irls`` fit reports the covariance of an M-estimator
(Huber, *Robust Statistics*, Wiley 1981, sec. 7.6; Street, Carroll and
Ruppert, The American Statistician 42, 152-154, 1988):

    C = K^2 s^2 [sum psi(u_i)^2 / (n - p)] / [sum psi'(u_i) / n]^2 (J^T J)^-1,

with ``u_i = (y_i - f_i) / s``, ``s = MAD / 0.6745`` of the residuals,
``K = 1 + (p / n) var(psi') / mean(psi')^2`` and ``J`` the unweighted
Jacobian at the solution. The oracle below evaluates that formula with numpy
at the values the core returns, for the three weight functions. With every
residual inside the Huber corner the formula is the least-squares
``RSS / (n - p) (J^T J)^-1``, so ``irls`` then reports the stderrs of ``lm``.
The standard errors are in data units and scale with the data.

When the fit is exact (the exact-fit property of robust regression,
Rousseeuw and Leroy 1987), the robust scale vanishes against the spread of
the data, the MAD scale at most ``1e-12 * (max y - min y)``, or against the
residuals, the MAD scale at most ``1e-6`` times their root mean square. The
covariance and every standard error are then withheld with a
``covariance_ill_conditioned`` warning. An offset of the data changes neither
that decision nor the standard errors, and heavily contaminated data are not
exact fits.
"""

from __future__ import annotations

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

KEYS = ("g.amplitude", "g.center", "g.sigma")
X = np.linspace(-5.0, 5.0, 161)
HUBER_K = 1.345
BISQUARE_C = 4.685
CAUCHY_GAMMA = 2.385


def _graph(scale: float) -> FitGraph:
    """One unbounded Gaussian started at amplitude ``0.9 * scale``."""
    return FitGraph(
        nodes=[
            ModelNodeSpec(
                id="g",
                model_type=ModelType.GAUSSIAN,
                parameters={
                    "amplitude": Parameter(value=0.9 * scale),
                    "center": Parameter(value=0.25),
                    "sigma": Parameter(value=0.75),
                },
            ),
        ],
    )


def _gauss(p: np.ndarray) -> np.ndarray:
    """``A exp(-(x - c)^2 / (2 w^2))`` on ``X``."""
    return p[0] * np.exp(-((X - p[1]) ** 2) / (2.0 * p[2] ** 2))


def _jacobian(p: np.ndarray) -> np.ndarray:
    """Analytic Jacobian of :func:`_gauss` in amplitude, centre, width."""
    g = np.exp(-((X - p[1]) ** 2) / (2.0 * p[2] ** 2))
    d = X - p[1]
    return np.column_stack([g, p[0] * g * d / p[2] ** 2, p[0] * g * d**2 / p[2] ** 3])


def _outlier_data(seed: int, scale: float = 1.0) -> np.ndarray:
    """``scale * (truth + 0.01 N(0, 1))`` with +0.4 at every eleventh point."""
    rng = np.random.default_rng(seed)
    y = _gauss(np.array([1.0, 0.3, 0.8])) + 0.01 * rng.standard_normal(X.size)
    y[np.arange(X.size) % 11 == 4] += 0.4
    return scale * y


def _psi(kind: str, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``psi(u)`` and ``psi'(u)`` of the weight function ``kind``."""
    if kind == "huber":
        return np.clip(u, -HUBER_K, HUBER_K), (np.abs(u) <= HUBER_K).astype(float)
    if kind == "bisquare":
        t = (u / BISQUARE_C) ** 2
        inside = np.abs(u) < BISQUARE_C
        return np.where(inside, u * (1 - t) ** 2, 0.0), np.where(inside, (1 - t) * (1 - 5 * t), 0.0)
    t = (u / CAUCHY_GAMMA) ** 2
    return u / (1 + t), (1 - t) / (1 + t) ** 2


def _huber_stderr(kind: str, p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Huber's standard errors at ``p`` for the data ``y``."""
    r = y - _gauss(p)
    s = np.median(np.abs(r)) / 0.6745
    psi, dpsi = _psi(kind, r / s)
    n, k = y.size, p.size
    mean = dpsi.mean()
    factor = (1.0 + k / n * dpsi.var() / mean**2) ** 2 * s**2 * (psi @ psi / (n - k)) / mean**2
    jac = _jacobian(p)
    return np.sqrt(np.diag(factor * np.linalg.inv(jac.T @ jac)))


def _fit(
    y: np.ndarray,
    solver: str,
    scale: float = 1.0,
    tolerance: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray]:
    """Values and stderrs of a fit without sigma."""
    result = fit(
        _graph(scale),
        MeasurementData(x=X.tolist(), y=y.tolist()),
        FitOptions(solver=solver, max_iterations=200, tolerance=tolerance),
    )
    assert result.success, result.message
    values = np.array([result.parameters[k].value for k in KEYS])
    stderr = np.array([result.parameters[k].stderr for k in KEYS], dtype=float)
    return values, stderr


@pytest.mark.parametrize(
    ("solver", "kind"),
    [("irls", "huber"), ("irls:bisquare", "bisquare"), ("irls:cauchy", "cauchy")],
)
def test_irls_without_sigma_reports_huber_covariance(solver: str, kind: str) -> None:
    """The reported stderrs equal Huber's formula evaluated by numpy."""
    y = _outlier_data(11)
    values, stderr = _fit(y, solver)
    np.testing.assert_allclose(stderr, _huber_stderr(kind, values, y), rtol=1e-12)


def test_irls_with_every_weight_one_reports_lm_stderrs() -> None:
    """Residuals of equal size and alternating sign keep every Huber weight at 1."""
    y = _gauss(np.array([1.0, 0.3, 0.8])) + 0.01 * np.where(np.arange(X.size) % 2 == 0, 1.0, -1.0)
    _, lm = _fit(y, "lm")
    _, irls = _fit(y, "irls")
    np.testing.assert_allclose(irls, lm, rtol=1e-13)


@pytest.mark.parametrize("solver", ["irls", "irls:bisquare", "irls:cauchy"])
def test_irls_without_sigma_stderrs_scale_with_the_data(solver: str) -> None:
    """Amplitude stderr scales with the data; centre and width stderrs do not move.

    The tolerance of 1e-25 keeps the partly absolute LM stopping rules from
    ending the small-scale fits early, so every fit ends at the same point in
    units of the scale.
    """
    _, base = _fit(_outlier_data(3), solver, tolerance=1e-25)
    for scale in (1e-4, 1e-8, 1e-12):
        _, stderr = _fit(_outlier_data(3, scale), solver, scale=scale, tolerance=1e-25)
        np.testing.assert_allclose(stderr / np.array([scale, 1.0, 1.0]), base, rtol=1e-8)


def _assert_collapsed(result: FitResult) -> None:
    """No covariance, no standard error, and the exact-fit warning."""
    assert result.covariance is None
    assert all(p.stderr is None for p in result.parameters.values())
    kinds = [w.kind for w in result.warnings]
    assert kinds == ["covariance_ill_conditioned"], kinds
    assert result.warnings[0].message.startswith(
        "exact fit: the robust scale vanishes against the spread of the data or of the residuals, "
        "so no robust covariance exists: ",
    )


@pytest.mark.parametrize("solver", ["irls", "irls:bisquare", "irls:cauchy"])
def test_irls_without_sigma_withholds_stderrs_on_background_free_counts(solver: str) -> None:
    """Poisson counts of a Gaussian peak without background: most channels are 0.

    126 of 201 channels have an expected count below 1e-12 of the peak and
    observe 0. The fitted tails there are tiny but not zero (down to about
    1e-86), so no per-point rounding bound calls them exact, yet the MAD scale
    is below 1e-16 of the spread of the counts: the fit is exact against the
    data. Huber's covariance would be about 1e-12 of the true spread; it is
    withheld with a warning instead, on every one of 300 draws.
    """
    x = np.linspace(-6.0, 6.0, 201)
    lam = 50.0 * np.exp(-(x**2) / (2.0 * 0.3**2))
    rng = np.random.default_rng(5151)
    graph = FitGraph(
        nodes=[
            ModelNodeSpec(
                id="g",
                model_type=ModelType.GAUSSIAN,
                parameters={
                    "amplitude": Parameter(value=45.0),
                    "center": Parameter(value=0.02),
                    "sigma": Parameter(value=0.28),
                },
            ),
        ],
    )
    for _ in range(300):
        y = rng.poisson(lam).astype(float)
        result = fit(graph, MeasurementData(x=x.tolist(), y=y.tolist()), FitOptions(solver=solver))
        _assert_collapsed(result)


@pytest.mark.parametrize("solver", ["irls", "irls:bisquare", "irls:cauchy"])
def test_irls_without_sigma_withholds_stderrs_when_the_tails_underflow(solver: str) -> None:
    """A narrow Gaussian whose tails are exactly 0, noise on the peak only."""
    x = np.linspace(-6.0, 6.0, 201)
    y = np.exp(-(x**2) / (2.0 * 0.05**2))
    peak = np.abs(x) < 0.5
    y[peak] += 0.01 * np.random.default_rng(4444).standard_normal(int(peak.sum()))
    graph = FitGraph(
        nodes=[
            ModelNodeSpec(
                id="g",
                model_type=ModelType.GAUSSIAN,
                parameters={
                    "amplitude": Parameter(value=0.9),
                    "center": Parameter(value=0.01),
                    "sigma": Parameter(value=0.06),
                },
            ),
        ],
    )
    result = fit(
        graph,
        MeasurementData(x=x.tolist(), y=y.tolist()),
        FitOptions(solver=solver, max_iterations=500),
    )
    _assert_collapsed(result)


@pytest.mark.parametrize("solver", ["irls", "irls:bisquare", "irls:cauchy"])
def test_irls_without_sigma_withholds_stderrs_on_noise_free_data(solver: str) -> None:
    """Noise-free data: the fit ends a few ulp from the data, an exact fit."""
    y = _gauss(np.array([1.0, 0.3, 0.8]))
    result = fit(
        _graph(1.0),
        MeasurementData(x=X.tolist(), y=y.tolist()),
        FitOptions(solver=solver, max_iterations=200, tolerance=1e-10),
    )
    _assert_collapsed(result)


OFFSET_KEYS = (*KEYS, "c.c")
OFFSET_TRUTH = np.array([1.0, 0.3, 0.8, 0.0])


def _offset_graph(c: float) -> FitGraph:
    """The Gaussian of :func:`_graph` plus a constant started at ``c``."""
    graph = _graph(1.0)
    constant = ModelNodeSpec(
        id="c",
        model_type=ModelType.CONSTANT,
        parameters={"c": Parameter(value=c)},
    )
    return FitGraph(nodes=[*graph.nodes, constant])


def _offset_fit(y: np.ndarray, c: float, solver: str) -> tuple[FitResult, np.ndarray, np.ndarray]:
    """Result, values (offset ``c`` removed from ``c.c``) and stderrs."""
    result = fit(
        _offset_graph(c),
        MeasurementData(x=X.tolist(), y=y.tolist()),
        FitOptions(solver=solver, max_iterations=200, tolerance=1e-10),
    )
    assert result.success, result.message
    values = np.array([result.parameters[k].value for k in OFFSET_KEYS]) - np.array(
        [0.0, 0.0, 0.0, c],
    )
    stderr = np.array(
        [np.nan if (e := result.parameters[k].stderr) is None else e for k in OFFSET_KEYS],
    )
    return result, values, stderr


def _offset_shape(rng: np.random.Generator) -> np.ndarray:
    """Gaussian + 1e-7 N(0, 1), with outliers of 5e-6 (50 noise SD) at every eleventh point."""
    spikes = np.where(np.arange(X.size) % 11 == 4, 5e-6, 0.0)
    return _gauss(OFFSET_TRUTH[:3]) + 1e-7 * rng.standard_normal(X.size) + spikes


@pytest.mark.parametrize(
    ("solver", "band"),
    [("irls", (0.9, 1.3)), ("irls:bisquare", (0.9, 1.15)), ("irls:cauchy", (0.9, 1.15))],
)
def test_irls_without_sigma_reports_stderrs_on_a_large_offset(
    solver: str,
    band: tuple[float, float],
) -> None:
    """``y = 1e6 + peak`` with noise 1e-7: the spread of y is 1, the fit is not exact.

    The noise is 1e-13 of ``max |y|``, so a scale floor relative to ``max |y|``
    withheld these standard errors and gave the outliers the weights of a
    scale ten times the noise. Against the spread of y the fit is not exact:
    the standard errors are reported, they and the values match the fit with
    the offset removed, and over 200 draws the mean standard error matches the
    spread of the estimates.
    """
    rng = np.random.default_rng(20261203)
    values, stderrs = [], []
    for draw in range(200):
        shape = _offset_shape(rng)
        result, v, se = _offset_fit(1e6 + shape, 1e6, solver)
        assert result.warnings == [], result.warnings
        assert result.covariance is not None
        if draw == 0:
            _, v0, se0 = _offset_fit(shape, 0.0, solver)
            np.testing.assert_allclose(se, se0, rtol=0.02)
            assert np.all(np.abs(v - v0) < 0.2 * se0), (v - v0) / se0
        values.append(v)
        stderrs.append(se)
    ratio = np.mean(stderrs, axis=0) / np.std(values, axis=0, ddof=1)
    assert np.all((ratio >= band[0]) & (ratio < band[1])), ratio


COUNT_X = np.linspace(-6.0, 6.0, 201)
COUNT_AMPLITUDES = (3.0, 10.0, 50.0)
COUNT_BACKGROUNDS = (0.0, 1e-3, 0.01, 0.05, 0.2, 1.0)


def _count_graph(amplitude: float, bounded: bool) -> FitGraph:
    """Gaussian started near ``amplitude`` plus a constant, free or bounded at 0."""
    constant = Parameter(value=0.1, min=0.0) if bounded else Parameter(value=0.1)
    return FitGraph(
        nodes=[
            ModelNodeSpec(
                id="g",
                model_type=ModelType.GAUSSIAN,
                parameters={
                    "amplitude": Parameter(value=0.9 * amplitude),
                    "center": Parameter(value=0.02),
                    "sigma": Parameter(value=0.28),
                },
            ),
            ModelNodeSpec(id="c", model_type=ModelType.CONSTANT, parameters={"c": constant}),
        ],
    )


def _exact_fit_warned(result: FitResult) -> bool:
    return any(w.message.startswith("exact fit: ") for w in result.warnings)


@pytest.mark.parametrize("background", COUNT_BACKGROUNDS)
@pytest.mark.parametrize("solver", ["irls", "irls:bisquare", "irls:cauchy"])
def test_irls_without_sigma_withholds_stderrs_on_low_counts_with_a_background(
    solver: str,
    background: float,
) -> None:
    """Low-count Poisson spectra fitted with a Gaussian plus a constant background.

    A Gaussian of 3, 10 or 50 counts at the peak (width 5 channels) on a
    background of 0 to 1 count per channel, 201 channels, the first 10 draws
    of each cell, the background free or bounded at 0. With more than half of
    the channels at 0 the robust fit pulls the background to 0 and the fit is
    exact; its MAD scale stops near the floor of the scale, on either side of
    it, but stays below 1e-6 of the RMS of the residuals. Every such fit is
    withheld with the exact-fit warning. With a background of 1 count per
    channel (fewer than half of the channels at 0) no fit is withheld as
    exact.

    Known limit, not hit by these draws: 10 of 1800 Huber fits at 0.2 counts
    per channel stop just above that ratio and keep their standard errors.
    """
    cells = [(a, b) for a in COUNT_AMPLITUDES for b in COUNT_BACKGROUNDS]
    seeds = np.random.SeedSequence(20261205).spawn(len(cells))
    degenerate = 0
    for (amplitude, cell_background), seed in zip(cells, seeds, strict=True):
        if cell_background != background:
            continue
        rng = np.random.default_rng(seed)
        lam = amplitude * np.exp(-(COUNT_X**2) / (2.0 * 0.3**2)) + background
        for _ in range(10):
            y = rng.poisson(lam).astype(float)
            zeros = int(np.sum(y == 0))
            for bounded in (False, True):
                result = fit(
                    _count_graph(amplitude, bounded),
                    MeasurementData(x=COUNT_X.tolist(), y=y.tolist()),
                    FitOptions(solver=solver),
                )
                label = (amplitude, background, bounded, zeros)
                if zeros > COUNT_X.size // 2:
                    degenerate += 1
                    assert result.covariance is None, label
                    assert all(p.stderr is None for p in result.parameters.values()), label
                    assert _exact_fit_warned(result), (label, result.warnings)
                else:
                    assert not _exact_fit_warned(result), (label, result.warnings)
    # Up to 0.2 counts per channel every draw has more than half of the
    # channels at 0; at 1 count per channel none has.
    assert degenerate == (60 if background < 1.0 else 0), degenerate


@pytest.mark.parametrize("solver", ["irls", "irls:bisquare", "irls:cauchy"])
def test_irls_without_sigma_does_not_withhold_gross_outliers_as_exact(solver: str) -> None:
    """Heavy contamination is not an exact fit.

    A Gaussian with noise 0.01 and 45 % of the points moved by +-100 (1e4
    noise SD), or 30 % moved up by 1 (100 noise SD), 30 draws each. The MAD
    scale of the residuals stays far above 1e-6 of their RMS, so no fit
    carries the exact-fit warning.
    """
    rng = np.random.default_rng(20261208)
    truth = np.exp(-(COUNT_X**2) / 0.18)
    graph = FitGraph(
        nodes=[
            ModelNodeSpec(
                id="g",
                model_type=ModelType.GAUSSIAN,
                parameters={
                    "amplitude": Parameter(value=0.9),
                    "center": Parameter(value=0.02),
                    "sigma": Parameter(value=0.28),
                },
            ),
            ModelNodeSpec(
                id="c",
                model_type=ModelType.CONSTANT,
                parameters={"c": Parameter(value=0.1)},
            ),
        ],
    )
    for design in ("two-sided", "one-sided"):
        for draw in range(30):
            y = truth + 0.01 * rng.standard_normal(COUNT_X.size)
            if design == "two-sided":
                moved = rng.random(COUNT_X.size) < 0.45
                y[moved] += 100.0 * rng.choice([-1.0, 1.0], int(moved.sum()))
            else:
                moved = rng.random(COUNT_X.size) < 0.30
                y[moved] += 1.0
            result = fit(
                graph,
                MeasurementData(x=COUNT_X.tolist(), y=y.tolist()),
                FitOptions(solver=solver),
            )
            assert not _exact_fit_warned(result), (design, draw, result.warnings)
