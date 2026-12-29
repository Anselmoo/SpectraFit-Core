r"""Fits with ties agree with the same model written without ties.

The derivative of a tied model is the chain rule through its ties, exact at any position and
width. Two references hold it: a graph without ties in which the ties are substituted by hand,
fitted by the same solver, and SciPy's ``least_squares`` with the substituted model and its
closed-form Jacobian. The peaks lie at 7100 with widths 1 and 0.01, where a forward difference
with a step taken from the position is off by up to 1 %.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from scipy.optimize import least_squares
from spectrafit_core import (
    ExprEdge,
    FitGraph,
    FitOptions,
    GlobalFitGraph,
    MeasurementData,
    ModelNodeSpec,
    Parameter,
    fit,
)

if TYPE_CHECKING:
    from spectrafit_core import FitResult

CENTER = 7100.0
NOISE = 0.02
SOLVERS = ("lm", "trf", "geodesic", "dogleg", "newton-cg", "lm-legacy", "irls", "global")

# Largest difference to the reference: values in standard errors, standard errors relative.
VALUE_TOL = 1e-4
STDERR_TOL = 1e-5


def _gauss(x: np.ndarray, amplitude: float, center: float, sigma: float) -> np.ndarray:
    return amplitude * np.exp(-0.5 * ((x - center) / sigma) ** 2)


def _peak(
    node_id: str,
    amplitude: float,
    center: float,
    sigma: float,
    width: float,
    *,
    factor: float = 1.0,
) -> ModelNodeSpec:
    """A Gaussian boxed as the global search needs, its amplitude box times ``factor``."""
    return ModelNodeSpec(
        id=node_id,
        model_type="gaussian",
        parameters={
            "amplitude": Parameter(value=amplitude, min=0.1 * factor, max=20.0 * factor),
            "center": Parameter(value=center, min=CENTER - 4 * width, max=CENTER + 4 * width),
            "sigma": Parameter(value=sigma, min=0.2 * width, max=5.0 * width),
        },
    )


def _edge(target: str, expression: str) -> ExprEdge:
    node, param = target.split(".")
    return ExprEdge(target_node=node, target_param=param, expression=expression)


def _assert_same(
    tied: FitResult,
    untied: FitResult,
    factors: dict[str, tuple[str, float]],
) -> None:
    """``tied[key] == factor * untied[other]`` for values and standard errors."""
    assert tied.success, tied.message
    assert untied.success, untied.message
    for key, (other, factor) in factors.items():
        got, want = tied.parameters[key], untied.parameters[other]
        assert got.stderr is not None, key
        assert want.stderr is not None, other
        shift = abs(got.value - factor * want.value) / (factor * want.stderr)
        assert shift < VALUE_TOL, f"{key}: {shift:.1e} standard errors"
        assert got.stderr == pytest.approx(factor * want.stderr, rel=STDERR_TOL), key


@pytest.mark.parametrize("width", [1.0, 0.01])
@pytest.mark.parametrize("solver", SOLVERS)
def test_substituted_graph_gives_the_same_fit(solver: str, width: float) -> None:
    """``b`` copies position and width of ``a`` and has half its height: one peak of 1.5 heights.

    ``b.sigma`` follows ``a.sigma`` through ``c.sigma``, a chain of two ties, and ``c`` has a
    quarter of the height, so the sum is ``a`` with 1.75 times its amplitude.
    """
    rng = np.random.default_rng(11)
    x = np.linspace(CENTER - 6 * width, CENTER + 6 * width, 201)
    y = _gauss(x, 5.25, CENTER + 0.1 * width, 0.9 * width) + rng.normal(scale=NOISE, size=x.size)
    sigma = NOISE * (1.0 + 0.5 * np.cos(np.arange(x.size)))
    data = MeasurementData(x=x, y=y, sigma=sigma)
    start = (2.0, CENTER - 0.2 * width, 1.2 * width)
    tied = FitGraph(
        nodes=[_peak(i, *start, width) for i in "abc"],
        expr_edges=[
            _edge("b.amplitude", "0.5 * a.amplitude"),
            _edge("b.center", "a.center"),
            _edge("b.sigma", "c.sigma"),
            _edge("c.amplitude", "b.amplitude / 2"),
            _edge("c.center", "(a.center + b.center) / 2"),
            _edge("c.sigma", "a.sigma"),
        ],
    )
    untied = FitGraph(nodes=[_peak("p", 1.75 * start[0], *start[1:], width, factor=1.75)])
    options = FitOptions(solver=solver, max_iterations=500, seed=3)
    _assert_same(
        fit(tied, data, options),
        fit(untied, data, options),
        {
            "a.amplitude": ("p.amplitude", 1 / 1.75),
            "a.center": ("p.center", 1.0),
            "a.sigma": ("p.sigma", 1.0),
            "b.sigma": ("p.sigma", 1.0),
            "c.center": ("p.center", 1.0),
        },
    )


@pytest.mark.parametrize("width", [1.0, 0.01])
@pytest.mark.parametrize("solver", SOLVERS)
def test_shared_local_parameters_equal_a_shared_node(solver: str, width: float) -> None:
    """Sharing every parameter of a local node over three datasets is one global node.

    The datasets have different weights, so a tied column weighted by the wrong dataset shows.
    """
    rng = np.random.default_rng(5)
    x = np.linspace(CENTER - 6 * width, CENTER + 6 * width, 121)
    datasets = []
    for noise in (0.01, 0.03, 0.1):
        y = _gauss(x, 3.0, CENTER + 0.2 * width, 1.1 * width) + rng.normal(scale=noise, size=x.size)
        datasets.append(MeasurementData(x=x, y=y, sigma=np.full(x.size, noise)))
    peak = _peak("p", 2.5, CENTER - 0.1 * width, 0.9 * width, width)
    options = FitOptions(solver=solver, max_iterations=500, seed=3)
    shared = GlobalFitGraph(
        global_nodes=[],
        local_nodes=[peak],
        n_slices=3,
        shared_local_params=["amplitude", "center", "sigma"],
    ).fit(datasets, options)
    one_node = fit(FitGraph(nodes=[peak]), datasets, options)
    names = ("amplitude", "center", "sigma")
    _assert_same(
        shared,
        one_node,
        {f"p_{name}": (f"p.{name}", 1.0) for name in names},
    )


@pytest.mark.parametrize("solver", [s for s in SOLVERS if s != "global"])
def test_parameter_scale_changes_no_tied_fit(solver: str) -> None:
    """``Parameter.scale`` conditions the solve; the fit and its errors stay the same.

    The scales differ by a factor of 20000 and reach every tied column through its source.
    """
    rng = np.random.default_rng(13)
    width = 0.01
    x = np.linspace(CENTER - 6 * width, CENTER + 9 * width, 301)
    y = _gauss(x, 3.0, CENTER, 0.9 * width) + _gauss(x, 1.5, CENTER + 3 * width, 0.9 * width)
    data = MeasurementData(x=x, y=y + rng.normal(scale=NOISE, size=x.size))

    def graph(scales: dict[str, float]) -> FitGraph:
        first = _peak("a", 2.5, CENTER + 0.2 * width, width, width)
        for name, scale in scales.items():
            first.parameters[name] = first.parameters[name].model_copy(update={"scale": scale})
        return FitGraph(
            nodes=[first, _peak("b", 1.0, CENTER + 3 * width, width, width)],
            expr_edges=[_edge("b.sigma", "a.sigma"), _edge("b.amplitude", "0.5 * a.amplitude")],
        )

    options = FitOptions(solver=solver, max_iterations=500)
    plain = fit(graph({}), data, options)
    scaled = fit(graph({"amplitude": 100.0, "center": 0.1, "sigma": 0.005}), data, options)
    keys = ("a.amplitude", "a.center", "a.sigma", "b.center", "b.sigma")
    _assert_same(scaled, plain, {key: (key, 1.0) for key in keys})


@pytest.mark.parametrize("width", [1.0, 0.01])
@pytest.mark.parametrize("solver", [s for s in SOLVERS if s != "irls"])
def test_equal_area_doublet_matches_scipy(solver: str, width: float) -> None:
    """A doublet with a fixed splitting and equal areas, against the substituted model in SciPy.

    Ties: ``b.center = a.center + splitting`` and
    ``b.amplitude = a.amplitude * a.sigma / b.sigma``.
    """
    rng = np.random.default_rng(7)
    splitting = 3.0 * width
    x = np.linspace(CENTER - 6 * width, CENTER + 9 * width, 301)

    def model(p: np.ndarray) -> np.ndarray:
        a, c, s, t = p
        return _gauss(x, a, c, s) + _gauss(x, a * s / t, c + splitting, t)

    def jacobian(p: np.ndarray) -> np.ndarray:
        a, c, s, t = p
        z1, z2 = (x - c) / s, (x - c - splitting) / t
        e1, e2 = np.exp(-0.5 * z1**2), np.exp(-0.5 * z2**2)
        height = a * s / t
        return np.column_stack(
            [
                e1 + e2 * s / t,
                a * e1 * z1 / s + height * e2 * z2 / t,
                a * e1 * z1**2 / s + e2 * a / t,
                height * e2 * (z2**2 - 1) / t,
            ],
        )

    truth = np.array([3.0, CENTER + 0.1 * width, 0.8 * width, 1.2 * width])
    y = model(truth) + rng.normal(scale=NOISE, size=x.size)
    start = np.array([2.5, CENTER, width, width])
    graph = FitGraph(
        nodes=[
            _peak("a", 2.5, CENTER, width, width),
            _peak("b", 1.0, CENTER + splitting, width, width),
        ],
        expr_edges=[
            _edge("b.center", f"a.center + {splitting!r}"),
            _edge("b.amplitude", "a.amplitude * a.sigma / b.sigma"),
        ],
    )
    data = MeasurementData(x=x, y=y, sigma=np.full(x.size, NOISE))
    result = fit(graph, data, FitOptions(solver=solver, max_iterations=500, seed=3))
    assert result.success, result.message

    tight = {"xtol": 1e-15, "ftol": 1e-15, "gtol": 1e-12}
    reference = least_squares(
        lambda p: (model(p) - y) / NOISE,
        start,
        jac=lambda p: jacobian(p) / NOISE,
        x_scale="jac",
        **tight,
    )
    covariance = np.linalg.inv(reference.jac.T @ reference.jac)
    keys = ("a.amplitude", "a.center", "a.sigma", "b.sigma")
    for key, value, stderr in zip(keys, reference.x, np.sqrt(np.diag(covariance)), strict=True):
        got = result.parameters[key]
        assert got.stderr is not None, key
        shift = abs(got.value - value) / stderr
        assert shift < VALUE_TOL, f"{key}: {shift:.1e} standard errors"
        assert got.stderr == pytest.approx(stderr, rel=STDERR_TOL), key
