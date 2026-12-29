"""Variable projection over several datasets that share their nonlinear parameters."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.optimize import least_squares
from spectrafit_core import (
    FitGraph,
    FitOptions,
    FitResult,
    MeasurementData,
    ModelNodeSpec,
    Parameter,
    SpecError,
    fit,
)

_RATES = {"k_0_1": 2.0, "k_1_2": 0.4, "k_2": 0.05}
_START = {"k_0_1": 1.5, "k_1_2": 0.5, "k_2": 0.04}
_BANDS = ((480.0, 25.0), (560.0, 35.0), (650.0, 30.0))


def _map() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A map of three species, 100 times and 200 wavelengths, with noise of 1e-3.

    The populations come from the matrix exponential, not from the engine.
    """
    k1, k2, k3 = _RATES.values()
    k = np.array([[-k1, 0.0, 0.0], [k1, -k2, 0.0], [0.0, k2, -k3]])
    times = np.concatenate([np.linspace(0.05, 4.0, 50), np.geomspace(4.2, 80.0, 50)])
    populations = np.array([expm(k * t)[:, 0] for t in times])
    wavelengths = np.linspace(420.0, 720.0, 200)
    spectra = np.array([np.exp(-0.5 * ((wavelengths - c) / w) ** 2) for c, w in _BANDS])
    noise = np.random.default_rng(7).normal(scale=1e-3, size=(100, 200))
    return times, spectra, populations @ spectra + noise


def _graph(n: int, *, amplitude: float = 0.5) -> FitGraph:
    """One node per wavelength, each with three amplitudes of its own and the shared rates."""

    def fixed(value: float) -> Parameter:
        return Parameter(value=value, vary=False)

    nodes = [
        ModelNodeSpec(
            id=f"w{i}",
            model_type="kinetic_species",
            dataset_index=i,
            parameters={f"amplitude_{s}": Parameter(value=amplitude) for s in range(3)}
            | {f"population_{s}": fixed(float(s == 0)) for s in range(3)}
            | {"center": fixed(0.0), "sigma": fixed(0.0)},
            shared={name: name for name in _RATES},
        )
        for i in range(n)
    ]
    return FitGraph(nodes=nodes, parameters={k: Parameter(value=v) for k, v in _START.items()})


def _fit(
    graph: FitGraph,
    x: np.ndarray,
    ys: np.ndarray,
    solver: str,
    **options: object,
) -> FitResult:
    data = [MeasurementData(x=x, y=y, sigma=np.full(len(x), 1e-3)) for y in ys.T]
    return fit(graph, data, FitOptions(solver=solver, tolerance=1e-10, **options))


def test_a_time_resolved_map_gives_its_lifetimes_and_agrees_with_lm() -> None:
    times, spectra, values = _map()
    projected = _fit(_graph(200), times, values, "varpro")
    joint = _fit(_graph(200), times, values, "lm")
    assert projected.success, projected.message
    assert joint.success, joint.message
    for name, rate in _RATES.items():
        tau = 1.0 / projected.parameters[name].value
        assert tau == pytest.approx(1.0 / rate, rel=0.01), name
        assert tau == pytest.approx(1.0 / joint.parameters[name].value, rel=1e-6), name
        errors = (projected.parameters[name].stderr, joint.parameters[name].stderr)
        assert errors[0] == pytest.approx(errors[1], rel=1e-5), name
    found = np.array(
        [[projected.parameters[f"w{i}.amplitude_{s}"].value for i in range(200)] for s in range(3)],
    )
    assert np.abs(found - spectra).max() < 0.02
    assert projected.chi2 == pytest.approx(joint.chi2, rel=1e-10)


def _peak(x: np.ndarray, a: float, c: float, w: float) -> np.ndarray:
    return a * np.exp(-0.5 * ((x - c) / w) ** 2)


_X = np.linspace(-4.0, 5.0, 60)
_HEIGHTS = (2.0, -0.7, 1.3)


def _peaks(*, scoped_baseline: bool = True, lowest: float = -np.inf) -> FitGraph:
    """Three datasets: a peak of its own height in each on a baseline of its own or of all."""

    def baseline(ident: str, dataset: int | None) -> ModelNodeSpec:
        return ModelNodeSpec(
            id=ident,
            model_type="constant",
            dataset_index=dataset,
            parameters={"c": Parameter(value=0.0)},
        )

    peaks = [
        ModelNodeSpec(
            id=f"p{i}",
            model_type="gaussian",
            dataset_index=i,
            parameters={"amplitude": Parameter(value=1.0, min=lowest)},
            shared={"center": "c", "sigma": "w"},
        )
        for i in range(3)
    ]
    base = [baseline(f"b{i}", i) for i in range(3)] if scoped_baseline else [baseline("b", None)]
    shape = {"c": Parameter(value=0.0), "w": Parameter(value=1.0)}
    return FitGraph(nodes=peaks + base, parameters=shape)


def _data(*, sigma: bool) -> list[MeasurementData]:
    rng = np.random.default_rng(11)
    noise = (0.01, 0.02, 0.04)
    return [
        MeasurementData(
            x=_X,
            y=_peak(_X, a, 0.4, 0.8) + 0.1 * i + rng.normal(scale=s, size=len(_X)),
            sigma=np.full(len(_X), s) if sigma else None,
        )
        for i, (a, s) in enumerate(zip(_HEIGHTS, noise, strict=True))
    ]


def test_datasets_with_their_own_heights_match_scipy() -> None:
    data = _data(sigma=True)
    result = fit(_peaks(), data, FitOptions(solver="varpro", tolerance=1e-10))
    assert result.success, result.message

    def residual(p: np.ndarray) -> np.ndarray:
        parts = [
            (_peak(_X, p[2 + i], p[0], p[1]) + p[5 + i] - np.asarray(d.y)) / np.asarray(d.sigma)
            for i, d in enumerate(data)
        ]
        return np.concatenate(parts)

    keys = ["c", "w", *(f"p{i}.amplitude" for i in range(3)), *(f"b{i}.c" for i in range(3))]
    other = least_squares(residual, [0.0, 1.0, *[1.0] * 3, *[0.0] * 3], xtol=1e-14, ftol=1e-14)
    errors = np.sqrt(np.diag(np.linalg.inv(other.jac.T @ other.jac)))
    for key, value, error in zip(keys, other.x, errors, strict=True):
        assert result.parameters[key].value == pytest.approx(value, abs=1e-5 * error), key
        assert result.parameters[key].stderr == pytest.approx(error, rel=1e-4), key
    assert result.chi2 == pytest.approx(2.0 * other.cost, rel=1e-10)


def test_a_minimum_without_a_further_step_is_a_success() -> None:
    """In a few of these fits rounding hides the last decrease before a tolerance is met."""
    curve = np.concatenate([_peak(_X, a, 0.4, 0.8) for a in _HEIGHTS])
    for seed in range(200):
        ys = curve + np.random.default_rng(seed).normal(scale=0.02, size=len(curve))
        data = [MeasurementData(x=_X, y=y) for y in ys.reshape(3, -1)]
        result = fit(_peaks(), data, FitOptions(solver="varpro"))
        assert result.stationarity is not None
        assert result.stationarity.stationary, seed
        assert result.success, (seed, result.message)


@pytest.mark.parametrize(
    ("graph", "options"),
    [
        (_peaks(lowest=0.0), {}),
        (_peaks(), {"noise_scale": "per_dataset"}),
        (_peaks(), {"noise_scale": "common"}),
    ],
    ids=["a height on its bound", "a scale per dataset", "one scale"],
)
def test_bounds_and_estimated_scales_agree_with_trf(graph: FitGraph, options: dict) -> None:
    runs = [
        fit(graph, _data(sigma=False), FitOptions(solver=solver, tolerance=1e-10, **options))
        for solver in ("varpro", "trf")
    ]
    assert all(run.success for run in runs)
    for key, p in runs[0].parameters.items():
        q = runs[1].parameters[key]
        assert p.value == pytest.approx(q.value, abs=1e-6), key
        assert (p.stderr is None) == (q.stderr is None), key
        if q.stderr is not None:
            assert p.stderr == pytest.approx(q.stderr, rel=1e-4), key


def test_a_dataset_without_any_free_height_keeps_its_residual() -> None:
    graph = _peaks()
    held = [
        node.model_copy(update={"parameters": {"c": Parameter(value=0.2, vary=False)}})
        if node.id == "b2"
        else node
        for node in graph.nodes
        if node.id != "p2"
    ]
    graph = FitGraph(nodes=held, parameters=graph.parameters)
    data = _data(sigma=True)
    result = fit(graph, data, FitOptions(solver="varpro"))
    assert result.success
    assert np.allclose(result.residuals[120:], np.asarray(data[2].y) - 0.2, atol=1e-15)


def test_a_height_of_all_datasets_is_refused_beside_nodes_of_one() -> None:
    graph = _peaks(scoped_baseline=False)
    with pytest.raises(SpecError, match="dataset_index") as info:
        fit(graph, _data(sigma=True), FitOptions(solver="varpro"))
    assert (info.value.kind, info.value.node) == ("unsupported_by_solver", "b")
    assert fit(graph, _data(sigma=True), FitOptions(solver="auto")).success
