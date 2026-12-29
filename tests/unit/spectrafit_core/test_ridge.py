"""The penalty on the linear parameters, ``FitOptions(ridge=...)``."""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.optimize import least_squares
from spectrafit_core import (
    FitGraph,
    FitOptions,
    FitResult,
    MeasurementData,
    SpecError,
    describe,
    fit,
)
from spectrafit_core.compose import constant, gaussian, moffat

_X = np.linspace(-4.0, 5.0, 80)
_SIGMA = 0.02


def _peak(c: float, w: float) -> np.ndarray:
    return np.exp(-0.5 * ((_X - c) / w) ** 2)


def _data(*, sigma: bool = True) -> MeasurementData:
    noise = np.random.default_rng(5).normal(scale=_SIGMA, size=len(_X))
    y = 2.0 * _peak(0.0, 0.8) + 1.0 * _peak(0.3, 0.9) + 0.2 + noise
    return MeasurementData(x=_X, y=y, sigma=np.full(len(_X), _SIGMA) if sigma else None)


def _graph(*, free_shape: bool, **a: float) -> FitGraph:
    shape = {"center_vary": free_shape, "sigma_vary": free_shape}
    return FitGraph(
        nodes=[
            gaussian("a", amplitude=1.0, center=0.0, sigma=0.8, **shape, **a),
            gaussian(
                "b",
                amplitude=1.0,
                center=0.3,
                sigma=0.9,
                center_vary=False,
                sigma_vary=False,
            ),
            constant("k", c=0.0),
        ],
    )


def _fit(
    graph: FitGraph,
    ridge: float | None,
    *,
    sigma: bool = True,
    **options: object,
) -> FitResult:
    solver = options.pop("solver", "varpro")
    options = FitOptions(solver=solver, ridge=ridge, tolerance=1e-10, **options)
    return fit(graph, _data(sigma=sigma), options)


@pytest.mark.parametrize(
    ("ridge", "sigma"),
    [(1e-3, True), (1.0, True), (1e4, True), (1e-3, False), (1.0, False)],
)
def test_fixed_shapes_give_the_closed_form(ridge: float, sigma: bool) -> None:
    r"""$c = (A^\mathsf{T} A + \lambda I)^{-1} A^\mathsf{T} y$ with weighted rows."""
    scale = _SIGMA if sigma else 1.0
    a = np.column_stack([_peak(0.0, 0.8), _peak(0.3, 0.9), np.ones_like(_X)]) / scale
    y = np.asarray(_data().y) / scale
    want = np.linalg.solve(a.T @ a + ridge * np.eye(3), a.T @ y)
    result = _fit(_graph(free_shape=False), ridge, sigma=sigma)
    assert result.success, result.message
    found = [result.parameters[key].value for key in ("a.amplitude", "b.amplitude", "k.c")]
    assert np.allclose(found, want, rtol=1e-9, atol=1e-12)
    assert result.chi2 == pytest.approx(np.sum((a @ want - y) ** 2), rel=1e-9)


@pytest.mark.parametrize("bound", [{}, {"amplitude_max": 1.2}], ids=["free", "bounded"])
def test_free_shapes_match_scipy(bound: dict[str, float]) -> None:
    ridge = 50.0
    y = np.asarray(_data().y)

    def residual(p: np.ndarray) -> np.ndarray:
        curve = p[0] * _peak(p[1], p[2]) + p[3] * _peak(0.3, 0.9) + p[4]
        return np.concatenate([(curve - y) / _SIGMA, np.sqrt(ridge) * p[[0, 3, 4]]])

    highest = bound.get("amplitude_max", np.inf)
    box = (np.full(5, -np.inf), np.array([highest, *[np.inf] * 4]))
    tight = {"xtol": 1e-15, "ftol": 1e-15, "gtol": 1e-15}
    other = least_squares(residual, [1.0, 0.0, 0.8, 1.0, 0.0], bounds=box, **tight)
    result = _fit(_graph(free_shape=True, **bound), ridge)
    assert result.success, result.message
    keys = ("a.amplitude", "a.center", "a.sigma", "b.amplitude", "k.c")
    found = [result.parameters[key].value for key in keys]
    assert np.allclose(found, other.x, atol=1e-5)
    penalty = ridge * sum(found[i] ** 2 for i in (0, 3, 4))
    assert result.chi2 + penalty == pytest.approx(2.0 * other.cost, rel=1e-9)


def test_a_ridge_tames_two_curves_that_are_almost_the_same() -> None:
    """Heights far apart with opposite signs come down to the size of the signal."""
    nodes = [
        gaussian(ident, amplitude=1.0, center=0.0, sigma=w, center_vary=False, sigma_vary=False)
        for ident, w in (("a", 1.0), ("b", 1.0001))
    ]
    t = np.linspace(-4.0, 4.0, 100)
    y = 3.0 * np.exp(-0.5 * t**2) + np.random.default_rng(2).normal(scale=0.01, size=100)
    data = MeasurementData(x=t, y=y)
    plain, tamed = (
        fit(FitGraph(nodes=nodes), data, FitOptions(solver="varpro", ridge=ridge))
        for ridge in (None, 1e-4)
    )
    size = [
        max(abs(p.value) for k, p in r.parameters.items() if "amp" in k) for r in (plain, tamed)
    ]
    assert size[0] > 20.0
    assert size[1] < 3.0
    assert tamed.rss < 1.05 * plain.rss


def test_auto_takes_variable_projection() -> None:
    """Also where it would not without a ridge."""
    graph = _graph(free_shape=True, amplitude_min=0.0)
    assert describe(graph, [len(_X)], options=FitOptions(solver="auto")).solver == "trf"
    assert (
        describe(graph, [len(_X)], options=FitOptions(solver="auto", ridge=1.0)).solver == "varpro"
    )
    chosen, named = (_fit(graph, 1.0, solver=solver) for solver in ("auto", "varpro"))
    assert chosen.parameters == named.parameters


@pytest.mark.parametrize(
    "solver",
    ["lm", "lm-legacy", "trf", "geodesic", "dogleg", "newton-cg", "irls", "global", "nnls"],
)
def test_other_solvers_refuse(solver: str) -> None:
    with pytest.raises(SpecError, match="does not support ridge") as info:
        _fit(_graph(free_shape=False), 1.0, solver=solver)
    assert info.value.kind == "unsupported_by_solver"


def test_a_graph_that_cannot_be_projected_is_refused_by_auto_too() -> None:
    graph = FitGraph(nodes=[moffat("m", amplitude=1.0, center=0.0, sigma=1.0, beta=1.5)])
    graph.nodes[0].parameters["amplitude"].vary = False
    with pytest.raises(SpecError) as info:
        _fit(graph, 1.0, solver="auto")
    assert info.value.kind == "unsupported_by_solver"


@pytest.mark.parametrize("ridge", [0.0, -1.0, float("nan"), float("inf"), 1e308])
def test_the_weight_is_a_finite_number_above_zero(ridge: float) -> None:
    with pytest.raises(ValueError, match="ridge"):
        FitOptions(ridge=ridge)


def test_options_and_result_without_a_ridge_are_written_as_before() -> None:
    assert "ridge" not in json.loads(FitOptions().model_dump_json())
    written = json.loads(FitOptions(ridge=2.0).model_dump_json())
    assert (written["ridge"], written["schema_version"]) == (2.0, "0.2")
    plain, penalised = (_fit(_graph(free_shape=False), ridge) for ridge in (None, 2.0))
    assert "regularisation" not in json.loads(plain.model_dump_json())
    text = penalised.model_dump_json()
    assert json.loads(text)["regularisation"] == {"ridge": 2.0}
    assert FitResult.model_validate_json(text).regularisation == penalised.regularisation
