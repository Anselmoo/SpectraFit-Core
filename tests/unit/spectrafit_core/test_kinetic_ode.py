"""``kinetic_ode``: a node whose curve is the solution of rate equations.

The solver of the equations is in no wheel. What does not need it is tested in every build, the
curves and fits only in one with the cargo feature ``ode``. That build is made with
``maturin develop --release --features pyo3/extension-module,ode``.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.integrate import solve_ivp
from spectrafit_core import (
    FitGraph,
    MeasurementData,
    SpecError,
    _core,
    describe,
    evaluate,
    fit,
    kinetic_ode,
    kinetic_species,
)
from spectrafit_core.models import ModelNodeSpec, kinetic_ode_names
from spectrafit_core.options import FitOptions

BUILT = json.loads(_core.capabilities()).get("ode") is True
needs_solver = pytest.mark.skipif(not BUILT, reason="the build lacks the cargo feature `ode`")

T = np.linspace(-1.0, 9.0, 120)


def _decay(k: float = 1.5, start: float = 1.0, **more: float) -> ModelNodeSpec:
    """A species that turns into a second, of which two vanish together."""
    given = {"amplitude_0": 2.0 * start, "amplitude_1": -1.0 * start, "k_1_1_to": 0.4 * start}
    return kinetic_ode("s", **given, k_0_1=k * start, center=0.3, center_vary=False, **more)


def _values(node: ModelNodeSpec) -> dict[str, float]:
    return {f"{node.id}.{name}": p.value for name, p in node.parameters.items()}


def _curve(node: ModelNodeSpec, x: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.asarray(evaluate(FitGraph(nodes=[node]), _values(node), MeasurementData(x=x, y=x)))


def test_the_names_state_the_reactions() -> None:
    names = kinetic_ode_names(
        ["amplitude_2", "k_1_2_to_0_2", "k_1_1_to_1_2", "k_0_1", "k_2", "k_1_0_to", "k_0_to_1"],
    )
    # The last two are second spellings of `k_0_1_to` and `k_0_1`.
    assert names[3:7] == ("k_0_1", "k_1_1_to_1_2", "k_1_2_to_0_2", "k_2")
    assert names[-3:] == ("center", "rtol", "atol")
    without_effect = ["amplitude_1", "k_0_1_to_0_1", "k_0_0_0_0_to_1", "k_0_5", "k_01"]
    assert not [n for n in kinetic_ode_names(without_effect) if n.startswith("k_")]


def test_the_factory_holds_the_populations_and_the_tolerances() -> None:
    node = _decay(population_0=5.0)
    held = {name: p.value for name, p in node.parameters.items() if not p.vary}
    want = {"population_0": 5.0, "population_1": 0.0, "center": 0.3, "rtol": 1e-10, "atol": 5e-13}
    assert held == pytest.approx(want, rel=1e-15)
    with pytest.raises(TypeError, match="missing required parameter 'amplitude_1'"):
        kinetic_ode("s", amplitude_0=1.0, k_0_1=1.0, center=0.0)
    with pytest.raises(TypeError, match="sigma"):
        _decay(sigma=0.1)
    with pytest.raises(TypeError, match="k_1_0_to"):
        _decay(k_1_0_to=1.0)


def test_a_free_tolerance_and_one_of_zero_are_refused() -> None:
    for more, kind in (({"rtol_vary": True}, "invalid_option"), ({"rtol": 0.0}, "invalid_option")):
        graph = FitGraph(nodes=[_decay(**more)])
        with pytest.raises(SpecError) as refusal:
            fit(graph, MeasurementData(x=T, y=np.zeros_like(T)))
        assert (refusal.value.kind, refusal.value.node, refusal.value.param) == (kind, "s", "rtol")


@pytest.mark.skipif(BUILT, reason="the build has the cargo feature `ode`")
def test_a_build_without_the_solver_says_how_to_get_it() -> None:
    graph = FitGraph(nodes=[_decay()])
    data = MeasurementData(x=T, y=np.zeros_like(T))
    for run in (lambda: fit(graph, data), lambda: _curve(_decay(), T)):
        with pytest.raises(SpecError, match="--features pyo3/extension-module,ode") as refusal:
            run()
        assert (refusal.value.kind, refusal.value.node) == ("feature_not_built", "s")
    problems = [(p.kind, p.node) for p in describe(graph, [T.size]).problems]
    assert problems == [("feature_not_built", "s")]


@needs_solver
def test_the_curve_matches_scipy() -> None:
    """Robertson's stiff reactions from the names, against Radau with tight tolerances."""
    k = {"k_0_1": 0.04, "k_1_1_to_1_2": 3e7, "k_1_2_to_0_2": 1e4}
    amplitudes = np.array([1.0, 2e4, -0.6])
    seen = {f"amplitude_{i}": a for i, a in enumerate(amplitudes)}

    def slope(_t: float, y: NDArray[np.float64]) -> list[float]:
        a, b, c = 0.04 * y[0], 3e7 * y[1] ** 2, 1e4 * y[1] * y[2]
        return [-a + c, a - b - c, b]

    x = np.geomspace(1e-3, 1e4, 60)
    solved = solve_ivp(slope, (0, 1e4), [1, 0, 0], "Radau", x, rtol=1e-12, atol=1e-16)
    curve = _curve(kinetic_ode("s", **seen, **k, center=0.0), x)
    # The amplitude of the second species turns 5e-12 of its population into 1e-7.
    np.testing.assert_allclose(curve, amplitudes @ solved.y, rtol=0, atol=1e-7)


@needs_solver
def test_a_first_order_chain_agrees_with_kinetic_species() -> None:
    seen = {"amplitude_0": 1.0, "amplitude_1": 0.6, "amplitude_2": 0.3}
    rates = {"k_0_1": 1.5, "k_1_2": 0.3, "k_2": 0.02}
    x = np.sort(np.append(np.linspace(-2.0, 30.0, 400), 0.1))
    closed = _curve(kinetic_species("s", **seen, **rates, center=0.1, sigma=0.0), x)
    solved = _curve(kinetic_ode("s", **seen, **rates, center=0.1), x)
    after = x >= 0.1
    assert solved[np.argmax(after)] == pytest.approx(1.0, rel=1e-14)
    np.testing.assert_allclose(solved[after], closed[after], rtol=1e-7)
    assert not solved[~after].any()


@needs_solver
def test_data_that_start_at_time_zero_give_the_true_rate() -> None:
    """Two that vanish together, $1/(1 + 2kt)$, measured from the first moment on."""
    seen = {"amplitude_0": 0.8, "center": 0.0, "center_vary": False}
    graph = FitGraph(nodes=[kinetic_ode("s", **seen, k_0_0_to=0.7)])
    t = np.linspace(0.0, 10.0, 100)
    noise = np.full_like(t, 0.01)
    pulls = []
    for seed in range(20):
        y = 1.0 / (1.0 + t) + np.random.default_rng(seed).normal(scale=noise)
        result = fit(graph, MeasurementData(x=t, y=y, sigma=noise))
        assert result.success
        assert result.reduced_chi2 < 1.6
        found = [(result.parameters["s.k_0_0_to"], 0.5), (result.parameters["s.amplitude_0"], 1.0)]
        pulls.append([(p.value - truth) / p.stderr for p, truth in found])
    # The mean of 20 standard normal numbers.
    assert np.abs(np.mean(pulls, axis=0)).max() < 4.0 / np.sqrt(20)


@needs_solver
def test_a_fit_finds_the_rates_and_no_column_comes_from_differences(
    capfd: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    y = _curve(_decay(), T) + 1e-3 * np.sin(2.399 * np.arange(T.size))
    data = MeasurementData(x=T, y=y, sigma=np.full_like(T, 1e-3))
    monkeypatch.setenv("SPECTRAFIT_PROFILE", "1")
    result = fit(FitGraph(nodes=[_decay(start=1.2)]), data, FitOptions(solver="auto"))
    assert result.success
    for name, truth in {"k_0_1": 1.5, "k_1_1_to": 0.4, "amplitude_0": 2.0}.items():
        got = result.parameters[f"s.{name}"]
        assert got.stderr is not None
        assert got.value == pytest.approx(truth, rel=1e-3)
    assert "fd_columns=0" in capfd.readouterr().err


@needs_solver
def test_what_the_node_cannot_honour_is_refused() -> None:
    graph = FitGraph(nodes=[_decay()])
    data = MeasurementData(x=T, y=_curve(_decay(), T))
    for options in (
        FitOptions(solver="varpro"),
        FitOptions(solver="nnls"),
        FitOptions(jacobian="finite_difference"),
    ):
        with pytest.raises(SpecError) as refusal:
            fit(graph, data, options)
        assert refusal.value.kind == "unsupported_by_solver"


@needs_solver
def test_equations_without_a_solution_are_a_typed_error() -> None:
    """Two that meet become three: the population is infinite at 2."""
    node = kinetic_ode("g", amplitude_0=1.0, k_0_0_to_0_0_0=0.5, center=0.0)
    with pytest.raises(SpecError, match="node 'g'") as refusal:
        fit(FitGraph(nodes=[node]), MeasurementData(x=T, y=np.ones_like(T)))
    assert refusal.value.kind == "ode_not_solved"


def test_the_node_goes_through_json() -> None:
    graph = FitGraph(nodes=[_decay()])
    assert FitGraph.model_validate_json(graph.model_dump_json()) == graph
    kinds = [p.kind for p in describe(graph, [T.size]).problems]
    assert kinds == ([] if BUILT else ["feature_not_built"])
