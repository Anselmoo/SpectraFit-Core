r"""Fits that start, or could stop, where limits of relations and bounds meet.

A success has to be a minimum in the parameters of the graph: no step inside all limits lowers $\chi^2$. The
gradients and the expected end points come from NumPy and SciPy.
"""

from __future__ import annotations

import numpy as np
import pytest
import spectrafit_core as sc
from scipy.optimize import least_squares, nnls

X = np.linspace(-4.0, 4.0, 161)
NOISE = 0.01
ORDER = sc.Relation.ordered("a.center", "b.center")
HEIGHTS, WIDTHS = (0.9, 1.0), (0.6, 0.35)


def gaussian(a: float, c: float, s: float) -> np.ndarray:
    return a * np.exp(-0.5 * ((X - c) / s) ** 2)


def measured(y: np.ndarray, sigma: float = NOISE, **more: object) -> sc.MeasurementData:
    return sc.MeasurementData(x=X.tolist(), y=y.tolist(), sigma=[sigma] * X.size, **more)


def centres(
    heights: tuple,
    widths: tuple,
    start: tuple = (1.0, 1.0),
    window: float = 1.0,
) -> sc.FitGraph:
    """Two ordered centres in the window from -1 to 1 times ``window``; heights and widths are held."""
    nodes = [
        sc.ModelNodeSpec(
            id=name,
            model_type="gaussian",
            parameters={
                "amplitude": sc.Parameter(value=float(h), vary=False),
                "sigma": sc.Parameter(value=float(w), vary=False),
                "center": sc.Parameter(value=c, min=-window, max=window),
            },
        )
        for name, h, w, c in zip("ab", heights, widths, start, strict=True)
    ]
    return sc.FitGraph(nodes=nodes, relations=[ORDER])


def ends(result: sc.FitResult) -> list[float]:
    return [result.parameters[key].value for key in ("a.center", "b.center")]


# The upper peak lies outside the window, so its centre ends on the window's end.
OUTSIDE = gaussian(0.9, -0.5, 0.6) + gaussian(1.0, 1.2, 0.35)


@pytest.mark.parametrize("solver", ["lm", "trf", "geodesic", "auto", "global"])
def test_a_fit_leaves_the_corner_it_starts_in(solver: str) -> None:
    result = sc.fit(
        centres(HEIGHTS, WIDTHS),
        measured(OUTSIDE),
        sc.FitOptions(solver=solver, seed=1 if solver == "global" else None),
    )

    def residual(a: np.ndarray) -> np.ndarray:
        return (gaussian(0.9, a[0], 0.6) + gaussian(1.0, 1.0, 0.35) - OUTSIDE) / NOISE

    alone = least_squares(residual, [0.0], bounds=(-1.0, 1.0), xtol=1e-12, ftol=1e-12, gtol=1e-12)
    assert result.success
    assert ends(result) == pytest.approx([alone.x[0], 1.0], abs=1e-6)
    assert result.chi2 == pytest.approx(2.0 * alone.cost, rel=1e-9)
    assert result.relations[0].active is None
    assert result.parameters["b.center"].at_bound == "upper"
    start = gaussian(0.9, 1.0, 0.6) + gaussian(1.0, 1.0, 0.35)
    if solver != "global":
        assert result.init_fit == pytest.approx(start, abs=1e-14)


def test_explain_says_why_a_fit_left_in_the_corner_has_no_errors() -> None:
    """Every free parameter is on a bound, and yet the end point is no minimum."""
    widths = (0.5, 0.5)
    y = gaussian(0.9, -1.0, 0.5) + gaussian(1.0, 1.0, 0.5)
    graph = centres(HEIGHTS, widths, (-2.0, -2.0), window=2.0)
    result = sc.fit(graph, measured(y), sc.FitOptions(solver="lm-legacy"))
    assert result.stationarity is not None
    assert not result.stationarity.stationary
    assert result.covariance is None
    reasons = [result.parameters[key].stderr_reason for key in ("a.center", "b.center")]
    assert reasons == ["at_bound", "at_bound"]
    assert "No standard errors: " in result.explain()


def test_every_success_from_a_corner_is_a_minimum_within_the_limits() -> None:
    rng = np.random.default_rng(4201)
    successes = 0
    for _ in range(200):
        heights, widths = rng.uniform(0.4, 1.5, 2), rng.uniform(0.25, 0.8, 2)
        truth = (rng.uniform(-0.9, 0.9), rng.uniform(1.0, 1.6))
        y = sum(gaussian(*p) for p in zip(heights, truth, widths, strict=True))
        y = y + rng.normal(size=X.size) * NOISE
        result = sc.fit(centres(heights, widths), measured(y), sc.FitOptions(solver="lm"))
        if not result.success:
            continue
        successes += 1
        a, b = ends(result)
        curves = [gaussian(*p) for p in zip(heights, (a, b), widths, strict=True)]
        jacobian = np.column_stack(
            [f * (X - c) / w**2 for f, c, w in zip(curves, (a, b), widths, strict=True)],
        )
        residual = sum(curves) - y
        # At a minimum the gradient is a sum of the normals of the active limits with factors of at least 0.
        limits = [
            ([-1.0, 1.0], b - a),
            ([1.0, 0.0], a + 1.0),
            ([0.0, -1.0], 1.0 - b),
            ([-1.0, 0.0], 1.0 - a),
        ]
        normals = [normal for normal, room in limits if room < 1e-9]
        size = np.linalg.norm(jacobian, axis=0)
        gradient = jacobian.T @ residual / size / np.linalg.norm(residual)
        left = np.linalg.norm(gradient)
        if normals:
            left = nnls(np.array(normals).T / size[:, None], gradient)[1]
        assert left < 1e-3
    assert successes > 150


@pytest.mark.parametrize("solver", ["lm", "trf"])
def test_a_ratio_of_two_heights_that_start_at_zero(solver: str) -> None:
    # The third peak is fitted well, so nothing else speaks against the end point.
    third = gaussian(1.0, 3.0, 0.5)
    y = 0.5 * gaussian(1.0, 1.0, 0.5) - gaussian(1.0, -1.0, 0.5) + 9.0 * third
    nodes = [
        sc.ModelNodeSpec(
            id=name,
            model_type="gaussian",
            parameters={
                "amplitude": sc.Parameter(value=start, min=0.0),
                "center": sc.Parameter(value=c, vary=False),
                "sigma": sc.Parameter(value=0.5, vary=False),
            },
        )
        for name, c, start in (("a", -1.0, 0.0), ("b", 1.0, 0.0), ("c", 3.0, 8.0))
    ]
    limit = sc.Relation.ratio("b.amplitude", "a.amplitude", 0.1, 5.0)
    graph = sc.FitGraph(nodes=nodes, relations=[limit])
    result = sc.fit(graph, measured(y), sc.FitOptions(solver=solver))
    # The best ratio is the largest one, and with it the fit is linear in two heights.
    both = gaussian(1.0, -1.0, 0.5) + 5.0 * gaussian(1.0, 1.0, 0.5)
    height = np.linalg.lstsq(np.column_stack([both, third]), y)[0][0]
    assert result.success
    assert result.parameters["a.amplitude"].value == pytest.approx(height, rel=1e-6)
    assert result.relations[0].active == "upper"


def test_counts_and_robust_fits_leave_the_corner() -> None:
    expected = 200.0 * OUTSIDE + 20.0
    graph = centres((180.0, 200.0), WIDTHS)
    ground = sc.ModelNodeSpec(
        id="c",
        model_type="constant",
        parameters={"c": sc.Parameter(value=20.0, vary=False)},
    )
    graph = sc.FitGraph(nodes=[*graph.nodes, ground], relations=graph.relations)
    counts = np.random.default_rng(4202).poisson(expected).astype(float)
    data = sc.MeasurementData(x=X.tolist(), y=counts.tolist())
    for options in (
        sc.FitOptions(solver="lm", objective="poisson"),
        sc.FitOptions(solver="irls"),
        sc.FitOptions(solver="lm"),
    ):
        result = sc.fit(graph, data, options)
        assert result.success
        assert ends(result) == pytest.approx([-0.55, 1.0], abs=0.1)


def test_masked_points_change_nothing_in_a_corner() -> None:
    y = OUTSIDE.copy()
    mask = np.zeros(X.size, dtype=bool)
    mask[::7] = True
    y[mask] = 50.0
    graph, options = centres(HEIGHTS, WIDTHS), sc.FitOptions(solver="lm")
    masked = sc.fit(graph, measured(y, mask=mask.tolist()), options)
    keep = ~mask
    deleted = sc.MeasurementData(
        x=X[keep].tolist(),
        y=y[keep].tolist(),
        sigma=[NOISE] * int(keep.sum()),
    )
    alone = sc.fit(graph, deleted, options)
    assert masked.success
    assert ends(masked) == pytest.approx([-0.56, 1.0], abs=0.02)
    assert ends(masked) == ends(alone)
    assert masked.chi2 == alone.chi2


def test_a_corner_is_no_success_when_the_budget_leaves_no_restart() -> None:
    graph, data = centres(HEIGHTS, WIDTHS), measured(OUTSIDE)
    options = sc.FitOptions(solver="lm", budget=sc.Budget(max_nfev=1))
    result = sc.fit(graph, data, options)
    assert ends(result) == [1.0, 1.0]
    assert not result.success
    assert result.stationarity is not None
    assert not result.stationarity.stationary
    assert result.covariance is None
    assert all(p.stderr is None for p in result.parameters.values())


NOISES = {
    "varying": (np.linspace(0.005, 0.02, X.size),),
    "some": (np.full(X.size, 0.005), None),
    "both": (np.full(X.size, 0.005), np.full(X.size, 0.03)),
    "per_dataset": (None, None),
}


@pytest.mark.parametrize("solver", ["irls:huber", "irls:bisquare", "irls:cauchy"])
@pytest.mark.parametrize("name", NOISES)
def test_a_relation_off_its_limit_changes_no_robust_fit(solver: str, name: str) -> None:
    """The end point is judged with the noise each residual was weighed with."""
    rng = np.random.default_rng(5)
    data = []
    for sigma, level in zip(NOISES[name], (0.01, 0.03), strict=False):
        noise = level if sigma is None else sigma
        y = gaussian(0.9, -0.5, 0.6) + gaussian(1.0, 0.6, 0.35) + noise * rng.normal(size=X.size)
        y[::23] += 8 * level
        data.append(sc.MeasurementData(x=X, y=y, sigma=sigma))
    ordered = centres(HEIGHTS, WIDTHS, (-0.4, 0.5))
    scale = "per_dataset" if name == "per_dataset" else "common"
    options = sc.FitOptions(solver=solver, noise_scale=scale)
    alone = sc.fit(sc.FitGraph(nodes=ordered.nodes), data, options)
    result = sc.fit(ordered, data, options)
    assert alone.success
    assert result.success, result.message
    assert result.relations[0].active is None
    for key in ("a.center", "b.center"):
        stderr = alone.parameters[key].stderr
        assert ends(result) == pytest.approx(ends(alone), abs=1e-3 * stderr)
        assert result.parameters[key].stderr == pytest.approx(stderr, rel=1e-3)


def test_a_robust_fit_with_unequal_noise_leaves_a_corner() -> None:
    sigma = np.linspace(0.005, 0.02, X.size)
    y = OUTSIDE + sigma * np.random.default_rng(6).normal(size=X.size)
    data = [
        sc.MeasurementData(x=X, y=y, sigma=sigma),
        sc.MeasurementData(x=X, y=OUTSIDE + 0.03 * np.random.default_rng(7).normal(size=X.size)),
    ]
    result = sc.fit(centres(HEIGHTS, WIDTHS), data, sc.FitOptions(solver="irls"))
    assert result.success, result.message
    assert ends(result) == pytest.approx([-0.55, 1.0], abs=0.1)
