"""First-order kinetics of several species behind a Gaussian instrument response."""

from __future__ import annotations

import csv
from itertools import groupby
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from spectrafit_core import FitGraph, FitOptions, MeasurementData, SpecError, evaluate, fit
from spectrafit_core.compose import irf_exp, kinetic_species
from spectrafit_core.models import ModelNodeSpec

_TABLE = (
    Path(__file__).resolve().parents[3]
    / "crates"
    / "spectrafit-models"
    / "tests"
    / "data"
    / "kinetic_reference.csv"
)
_KIND = "kinetic_not_diagonalisable"
_SOLVERS = (
    "lm",
    "lm-legacy",
    "trf",
    "geodesic",
    "dogleg",
    "newton-cg",
    "varpro",
    "irls",
    "global",
    "auto",
)


def _curve(node: ModelNodeSpec, t: np.ndarray) -> np.ndarray:
    values = {f"{node.id}.{name}": p.value for name, p in node.parameters.items()}
    data = MeasurementData(x=t, y=np.zeros(len(t)))
    return np.asarray(evaluate(FitGraph(nodes=[node]), values, data))


def test_rates_up_to_twelve_orders_apart_match_the_matrix_exponential() -> None:
    """The table is the exponential of the matrix, convolved by a quadrature at 40 digits."""
    with _TABLE.open(encoding="utf-8") as handle:
        rows = [[float(cell) for cell in row] for row in list(csv.reader(handle))[1:]]
    slow = [key for key, _ in groupby(row[0] for row in rows)]
    assert len(slow) == 13
    assert (slow[0], slow[-1]) == pytest.approx((1e-2, 1e-12))
    for k2 in slow:
        block = np.array([row for row in rows if row[0] == k2])
        for species in range(3):
            seen = {f"amplitude_{i}": float(i == species) for i in range(3)}
            node = kinetic_species("s", **seen, k_0_1=1.0, k_1_2=k2, center=0.4, sigma=0.1)
            assert np.abs(_curve(node, block[:, 1]) - block[:, 2 + species]).max() <= 1e-12


def test_a_branched_scheme_with_a_way_back_matches_an_integrator() -> None:
    rates = {"k_0_1": 1.4, "k_1_0": 0.3, "k_0_2": 0.5, "k_1": 0.8, "k_2_1": 0.05}
    k = np.array([[-1.9, 0.3, 0.0], [1.4, -1.1, 0.05], [0.5, 0.0, -0.05]])
    t = np.linspace(0.1, 12.0, 60)
    start = [0.6, 0.0, 0.4]
    path = solve_ivp(lambda _, n: k @ n, (0.0, 12.0), start, t_eval=t, rtol=1e-12, atol=1e-13)
    amplitudes = (1.0, -2.0, 0.7)
    node = kinetic_species(
        "s",
        **{f"amplitude_{i}": a for i, a in enumerate(amplitudes)},
        **{f"population_{i}": p for i, p in enumerate(start)},
        **rates,
        center=0.0,
        sigma=0.0,
    )
    assert np.abs(_curve(node, t) - np.array(amplitudes) @ path.y).max() < 1e-10


@pytest.mark.parametrize("model", ["irf_exp", "kinetic_species"])
def test_data_that_start_at_time_zero_give_the_true_rate(model: str) -> None:
    """Without a response the first point has the full height, and a fit is not pulled by it."""
    held = {"center": 0.0, "center_vary": False, "sigma": 0.0, "sigma_vary": False}
    if model == "irf_exp":
        node = irf_exp("s", amplitude=0.8, tau=1.4, **held)
        truth = {"amplitude": 1.0, "tau": 2.0}
    else:
        node = kinetic_species("s", amplitude_0=0.8, k_0=0.7, **held)
        truth = {"amplitude_0": 1.0, "k_0": 0.5}
    np.testing.assert_array_equal(_curve(node, np.array([-1e-9, 0.0])), [0.0, 0.8])
    t = np.linspace(0.0, 10.0, 100)
    noise = np.full_like(t, 0.01)
    pulls = []
    for seed in range(20):
        y = np.exp(-0.5 * t) + np.random.default_rng(seed).normal(scale=noise)
        result = fit(FitGraph(nodes=[node]), MeasurementData(x=t, y=y, sigma=noise))
        assert result.success
        assert result.reduced_chi2 < 1.6
        found = {name: result.parameters[f"s.{name}"] for name in truth}
        pulls.append([(p.value - truth[name]) / p.stderr for name, p in found.items()])
    # The mean of 20 standard normal numbers.
    assert np.abs(np.mean(pulls, axis=0)).max() < 4.0 / np.sqrt(20)


_REFUSED = {
    "the same rate twice in a row": {"k_0_1": 0.7, "k_1": 0.7},
    "a rotation": {"k_0": -1.0, "k_0_1": 2.0, "k_1": 3.0, "k_1_0": -2.0},
}


@pytest.mark.parametrize("case", _REFUSED)
def test_rates_without_a_sum_of_decays_are_refused(case: str) -> None:
    """Never a number: neither from an evaluation nor from the start of any solver."""
    node = kinetic_species(
        "s",
        amplitude_0=1.0,
        amplitude_1=1.0,
        center=0.0,
        sigma=0.1,
        **_REFUSED[case],
    )
    t = np.linspace(-1.0, 8.0, 40)
    with pytest.raises(SpecError) as info:
        _curve(node, t)
    assert (info.value.kind, info.value.node) == (_KIND, "s")
    data = MeasurementData(x=t, y=np.exp(-np.abs(t)))
    for solver in _SOLVERS:
        with pytest.raises(SpecError) as info:
            fit(FitGraph(nodes=[node]), data, FitOptions(solver=solver))
        assert (info.value.kind, info.value.node) == (_KIND, "s"), solver


def test_a_circle_of_three_species_is_refused() -> None:
    node = kinetic_species(
        "s",
        **{f"amplitude_{i}": 1.0 for i in range(3)},
        k_0_1=1.0,
        k_1_2=1.0,
        k_2_0=1.0,
        center=0.0,
        sigma=0.1,
    )
    with pytest.raises(SpecError, match="oscillation"):
        _curve(node, np.linspace(0.0, 5.0, 11))


def _graph(k_0_1: float, k_1: float) -> FitGraph:
    seen = {"amplitude_0": 1.5, "amplitude_1": 2.0, "center": 0.1, "sigma": 0.15}
    return FitGraph(nodes=[kinetic_species("s", **seen, k_0_1=k_0_1, k_1=k_1)])


@pytest.mark.parametrize("solver", ["lm", "trf", "varpro", "auto"])
def test_a_scheme_is_found_from_noisy_data(solver: str) -> None:
    t = np.linspace(-1.0, 12.0, 300)
    # The two rates exchanged give the same curve with other amplitudes, so the start decides.
    truth = {"amplitude_0": 2.0, "amplitude_1": 3.0, "k_0_1": 1.8, "k_1": 0.3}
    curve = _curve(kinetic_species("s", **truth, center=0.3, sigma=0.2), t)
    y = curve + np.random.default_rng(3).normal(scale=0.01, size=len(t))
    result = fit(_graph(1.5, 0.4), MeasurementData(x=t, y=y), FitOptions(solver=solver))
    assert result.success
    for name, value in (truth | {"center": 0.3, "sigma": 0.2}).items():
        found = result.parameters[f"s.{name}"]
        assert abs(found.value - value) < 4.0 * found.stderr, name


@pytest.mark.parametrize("solver", ["varpro", "auto"])
def test_a_step_to_refused_rates_is_rejected(solver: str) -> None:
    """In about one of nine of these fits the way leads over rates that meet. The end is that of `lm`."""
    t = np.linspace(-1.0, 12.0, 200)
    held = {"center": 0.0, "sigma": 0.0}
    truth = {"amplitude_0": 1.0, "amplitude_1": 2.0, "k_0_1": 1.0, "k_1": 0.8}
    curve = _curve(kinetic_species("s", **truth, **held), t)
    start = kinetic_species(
        "s",
        amplitude_0=1.0,
        amplitude_1=1.0,
        k_0_1=1.5,
        k_1=0.5,
        **held,
        center_vary=False,
        sigma_vary=False,
    )
    graph = FitGraph(nodes=[start])
    for seed in range(60):
        y = curve + np.random.default_rng(seed).normal(scale=0.01, size=len(t))
        data = MeasurementData(x=t, y=y)
        result = fit(graph, data, FitOptions(solver=solver))
        joint = fit(graph, data, FitOptions(solver="lm"))
        assert result.termination != "numerical_error", seed
        assert result.chi2 == pytest.approx(joint.chi2, rel=1e-7), seed


def test_a_tied_rate_counts_at_its_tie() -> None:
    """The stated value of a tied rate is not used, so it may be one that is refused."""
    node = kinetic_species(
        "s",
        amplitude_0=1.0,
        amplitude_1=0.0,
        amplitude_1_vary=False,
        k_0_1=0.7,
        k_1=0.7,
        k_1_expr="s.k_0_1 / 4",
        center=0.0,
        sigma=0.1,
    )
    t = np.linspace(-1.0, 8.0, 60)
    y = _curve(kinetic_species("d", amplitude_0=1.5, k_0=0.9, center=0.0, sigma=0.1), t)
    result = fit(FitGraph(nodes=[node]), MeasurementData(x=t, y=y), FitOptions(solver="lm"))
    assert result.parameters["s.k_0_1"].value == pytest.approx(0.9)


@pytest.mark.parametrize(
    ("given", "message"),
    [
        ({"amplitude_0": 1.0, "k_0_1": 1.0}, "'amplitude_1'"),
        ({"amplitude_0": 1.0, "k_0_min": 0.0}, "'k_0'"),
        ({"amplitude_0": 1.0, "k_0": 1.0, "rate": 1.0}, "rate"),
        ({"amplitude_0": 1.0, "k_0_0": 1.0}, "k_0_0"),
    ],
)
def test_the_factory_names_what_is_missing_or_unknown(
    given: dict[str, float],
    message: str,
) -> None:
    with pytest.raises(TypeError, match=message):
        kinetic_species("s", **given, center=0.0, sigma=0.1)
