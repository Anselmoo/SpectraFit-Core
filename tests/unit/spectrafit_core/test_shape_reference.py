r"""The newer line shapes through the bindings, against 50-digit tables and their own identities.

The tables stand beside the Rust tests, with their mpmath generators. Values are compared with their
own size. So are derivatives, but with no less than $10^{-3}$ of the largest one of their column in the
set, because the rounding of $x - c$ alone is larger than any relative bound where a column crosses 0.
"""

from __future__ import annotations

import csv
import json
import math
from itertools import groupby
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pytest
from spectrafit_core import (
    _core,
    compose,
    evaluate,
    exp_conv_exp,
    exp_conv_exp_step,
    fit,
    gaussian2d_corr,
    sinusoid,
)
from spectrafit_core.data import MeasurementData
from spectrafit_core.graph import FitGraph
from spectrafit_core.testing import check_jvp

if TYPE_CHECKING:
    from collections.abc import Callable

    from spectrafit_core.graph import ModelNodeSpec

_DATA = Path(__file__).resolve().parents[3] / "crates" / "spectrafit-models" / "tests" / "data"
_PEAK = ("amplitude", "center", "sigma")
_NAMES: dict[str, tuple[str, ...]] = {
    "pci_approx": (*_PEAK, "asymmetry"),
    "exp_conv_exp": ("amplitude", "center", "lam1", "lam2"),
    "exp_conv_exp_step": ("amplitude", "center", "lam1", "lam2"),
    "exp_gaussian": (*_PEAK, "gamma"),
    "exp_gaussian_left": (*_PEAK, "gamma"),
    "exp_gaussian_step": (*_PEAK, "gamma"),
    "irf_exp": (*_PEAK, "tau"),
    "hill": ("amplitude", "x_half", "n"),
    "logarithmic": ("amplitude", "x_off"),
    "sinusoid": ("amplitude", "omega", "phase"),
    "gaussian2d": ("amplitude", "center_x", "center_y", "sigma_x", "sigma_y"),
    "gaussian2d_corr": ("amplitude", "center_x", "center_y", "sigma_x", "sigma_y", "rho"),
}
_TABLES = {
    "pci_reference.csv": ["pci_approx"],
    "exp_conv_reference.csv": [
        "exp_conv_exp",
        "exp_conv_exp_step",
        "exp_gaussian_left",
        "exp_gaussian_step",
    ],
    "closed_form_reference.csv": ["hill", "logarithmic", "sinusoid", "gaussian2d_corr"],
}
_TOLERANCE = {
    "pci_approx": (1e-14, 1e-12),
    "exp_conv_exp": (1e-13, 1e-12),
    "exp_conv_exp_step": (1e-13, 1e-12),
    "exp_gaussian_left": (1e-13, 1e-12),
    "exp_gaussian_step": (1e-13, 1e-12),
    "hill": (1e-13, 1e-12),
    "logarithmic": (1e-14, 1e-14),
    "sinusoid": (1e-14, 1e-13),
    "gaussian2d_corr": (1e-14, 1e-13),
}
_SMALL = 1e-3

Array = npt.NDArray[np.float64]


def _values(kind: str, x: Array, params: tuple[float, ...]) -> Array:
    """The kernel over ``x``; for two coordinates per point, the curve of a fit with nothing free."""
    named = dict(zip(_NAMES[kind], params, strict=True))
    held = {k: {"value": v, "vary": False} for k, v in named.items()}
    graph = FitGraph.model_validate(
        {"nodes": [{"id": "m", "model_type": kind, "parameters": held}]},
    )
    data = MeasurementData(x=x, y=np.zeros(len(x)))
    if x.ndim == 1:
        return np.asarray(evaluate(graph, {f"m.{k}": v for k, v in named.items()}, data))
    return np.asarray(fit(graph, data).best_fit)


def _jacobian(kind: str, x: Array, params: tuple[float, ...]) -> Array:
    named = dict(zip(_NAMES[kind], params, strict=True))
    meta, matrix = _core.kernel_jacobian(kind, json.dumps(named), x)
    assert json.loads(meta)["param_names"] == list(named)
    return matrix


def _sets(table: str, kind: str) -> list[tuple[Array, tuple[float, ...], Array, Array]]:
    with (_DATA / table).open(encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["kind"] == kind]
    n = len(_NAMES[kind])
    out = []
    for _, group in groupby(rows, key=lambda r: r["set"]):
        block = list(group)
        x = np.array([[float(r[k]) for k in ("x", "y") if r[k]] for r in block])
        params = tuple(float(block[0][f"p{i}"]) for i in range(n))
        value = np.array([float(r["f"]) for r in block])
        jacobian = np.array([[float(r[f"j{i}"]) for i in range(n)] for r in block])
        out.append((x if x.shape[1] == 2 else x[:, 0], params, value, jacobian))
    return out


def _error(got: Array, want: Array, size: Array) -> float:
    """Largest relative error; equal numbers of size 0 have none."""
    assert np.isfinite(got).all()
    same = got == want
    return float(np.max(np.where(same, 0.0, np.abs(got - want) / np.where(same, 1.0, size))))


@pytest.mark.parametrize(("table", "kind"), [(t, k) for t, ks in _TABLES.items() for k in ks])
def test_values_and_derivatives_match_the_table(table: str, kind: str) -> None:
    sets = _sets(table, kind)
    assert sets
    for x, params, value, jacobian in sets:
        assert _error(_values(kind, x, params), value, np.abs(value)) <= _TOLERANCE[kind][0]
        if kind == "gaussian2d_corr":  # `kernel_jacobian` takes one coordinate only
            continue
        size = np.maximum(np.abs(jacobian), _SMALL * np.abs(jacobian).max(axis=0))
        assert _error(_jacobian(kind, x, params), jacobian, size) <= _TOLERANCE[kind][1]


def test_a_decay_behind_a_response_keeps_twelve_digits() -> None:
    """Widths from a thousandth to a hundred lifetimes, wherever the value is above 1e-280."""
    sets = _sets("irf_exp_reference.csv", "irf_exp")
    assert sum(int((x > 0.0).sum()) for x, *_ in sets) == 500
    for x, params, value, jacobian in sets:
        seen = value > 1e-280
        assert _error(_values("irf_exp", x, params)[seen], value[seen], value[seen]) <= 1e-12
        size = np.maximum(np.abs(jacobian), _SMALL * np.abs(jacobian).max(axis=0))
        assert _error(_jacobian("irf_exp", x, params)[seen], jacobian[seen], size[seen]) <= 1e-12


def test_the_table_of_the_shifted_line_has_six_sets_of_41_points() -> None:
    sets = _sets("pci_reference.csv", "pci_approx")
    assert [len(x) for x, *_ in sets] == [41] * 6
    assert any(params[3] == 0.0 for _, params, *_ in sets)


@pytest.mark.parametrize("asymmetry", [-1.2, 0.0, 0.8, 2.0])
def test_the_amplitude_of_the_shifted_line_is_its_area(asymmetry: float) -> None:
    r"""Over $x = c + \sigma\tan\theta$ the whole axis is a finite range with a smooth integrand."""
    nodes, weights = np.polynomial.legendre.leggauss(120)
    theta = nodes * math.pi / 2.0
    center, sigma, amplitude = 0.7, 0.35, 1.9
    x = center + sigma * np.tan(theta)
    y = _values("pci_approx", x, (amplitude, center, sigma, asymmetry))
    area = float(np.sum(weights * y * sigma / np.cos(theta) ** 2) * math.pi / 2.0)
    assert area == pytest.approx(amplitude, rel=1e-10)


def test_the_shifted_line_is_finite_for_any_asymmetry_far_from_it() -> None:
    rng = np.random.default_rng(7)
    for _ in range(100):
        sigma = float(rng.uniform(0.01, 10.0))
        x = rng.uniform(-1e6, 1e6, 100) * sigma
        params = (1.0, 0.0, sigma, float(rng.uniform(-1e3, 1e3)))
        assert np.isfinite(_values("pci_approx", x, params)).all()
        assert np.isfinite(_jacobian("pci_approx", x, params)).all()


@pytest.mark.parametrize("kind", ["exp_conv_exp", "exp_conv_exp_step"])
def test_nearly_equal_rates_move_the_curve_by_no_more_than_its_slope(kind: str) -> None:
    rng = np.random.default_rng(11)
    for _ in range(1000):
        rate = float(rng.uniform(0.05, 20.0))
        step = rate * 10.0 ** float(rng.uniform(-14.0, -3.0))
        center = float(rng.uniform(-5.0, 5.0))
        x = center + np.linspace(0.0, 12.0 / rate, 25)
        apart = _values(kind, x, (1.0, center, rate, rate + step))
        equal = _values(kind, x, (1.0, center, rate, rate))
        slope = _jacobian(kind, x, (1.0, center, rate, rate))
        assert np.isfinite(slope).all()
        assert np.isfinite(_jacobian(kind, x, (1.0, center, rate, rate + step))).all()
        rounding = 4.0 * np.finfo(float).eps * np.abs(equal).max()
        assert np.abs(apart - equal).max() <= 10.0 * step * np.abs(slope[:, 3]).max() + rounding


@pytest.mark.parametrize("kind", ["exp_conv_exp", "exp_conv_exp_step"])
@pytest.mark.parametrize("rates", [(-1.0, 1.0), (-2.0, 1.0), (0.6, -0.3), (-0.3, -1.7)])
def test_the_derivatives_belong_to_the_curve_for_negative_rates(
    kind: str,
    rates: tuple[float, float],
) -> None:
    params = dict(zip(_NAMES[kind], (1.5, 0.1, *rates), strict=True))
    assert check_jvp(kind, params, np.linspace(-0.9, 6.1, 21)).passed


@pytest.mark.parametrize("factory", [exp_conv_exp, exp_conv_exp_step])
@pytest.mark.parametrize("rate", [-0.2, -0.4, -0.8])
def test_a_fit_recovers_a_negative_rate(
    factory: Callable[..., ModelNodeSpec],
    rate: float,
) -> None:
    """Data without noise from the textbook formula, not from the kernel."""
    x = np.linspace(-1.0, 12.0, 200)
    u = np.maximum(x, 0.0)
    slow, fast = np.exp(-rate * u), np.exp(-u)
    y = {
        exp_conv_exp: rate / (1.0 - rate) * (slow - fast),
        exp_conv_exp_step: 1.0 - (slow - rate * fast) / (1.0 - rate),
    }[factory]
    node = factory("m", amplitude=1.1, center=0.0, center_vary=False, lam1=0.95 * rate, lam2=1.1)
    result = fit(compose([node]).build(), MeasurementData(x=x, y=y))
    assert result.success
    got = [result.params[f"m.{name}"].value for name in ("amplitude", "lam1", "lam2")]
    np.testing.assert_allclose(got, [1.0, rate, 1.0], rtol=1e-6)


def test_the_left_tail_is_the_mirror_image_of_the_right_one() -> None:
    center, sigma = 1.25, 0.5
    offset = np.linspace(-10.0 * sigma, 10.0 * sigma, 10_000)
    right_x = center + offset
    params = (2.0, center, sigma, 0.8)
    left = _values("exp_gaussian_left", 2.0 * center - right_x, params)
    # The mirrored points are rounded; compare at the distance they really have. Two forms of the same
    # curve, each within 7.5e-16 of the height.
    right = _values("exp_gaussian", 2.0 * center - (2.0 * center - right_x), params)
    assert np.abs(left - right).max() <= 1.5e-15 * np.abs(right).max()


def test_hill_is_finite_at_every_positive_point_and_steepness() -> None:
    x = np.array([1e-300, 1e-100, 1.0, 1e100, 1e300])
    for n in (-50.0, -1.0, 0.0, 0.5, 2.0, 50.0):
        assert np.isfinite(_values("hill", x, (1.0, 1.0, n))).all()
        assert np.isfinite(_jacobian("hill", x, (1.0, 1.0, n))).all()
    rng = np.random.default_rng(3)
    for _ in range(100):
        x = 10.0 ** rng.uniform(-300.0, 300.0, 100)
        params = (1.0, 10.0 ** float(rng.uniform(-100.0, 100.0)), float(rng.uniform(-50.0, 50.0)))
        assert np.isfinite(_values("hill", x, params)).all()
        assert np.isfinite(_jacobian("hill", x, params)).all()


def test_hill_with_a_vanishing_steepness() -> None:
    r"""The distance from $A/2$ is $\frac{A}{4} n \lvert\ln(x/x_{1/2})\rvert$, here at most $1.727\,A\,n$."""
    x = np.logspace(-3.0, 3.0, 61)
    n = 1e-9
    half = _values("hill", x, (0.5, 1.0, n))
    assert np.abs(half - 0.25).max() <= 1e-9
    one = _values("hill", x, (1.0, 1.0, n))
    assert np.abs(one - 0.5).max() == pytest.approx(n * math.log(1e3) / 4.0, rel=1e-6)
    slope = _jacobian("hill", x, (1.0, 1.0, n))[:, 2]
    step = 1e-4
    up = _values("hill", x, (1.0, 1.0, n + step))
    down = _values("hill", x, (1.0, 1.0, n - step))
    np.testing.assert_allclose(slope, (up - down) / (2.0 * step), rtol=1e-5, atol=1e-11)


@pytest.mark.parametrize("argument", [0.0, -1e-300, -5.0])
def test_the_logarithm_is_nan_outside_its_domain(argument: float) -> None:
    x = np.array([argument, 1.0])
    value = _values("logarithmic", x, (2.0, 0.0))
    jacobian = _jacobian("logarithmic", x, (2.0, 0.0))
    assert np.isnan(value[0])
    assert np.isnan(jacobian[0]).all()
    assert np.isfinite(value[1])
    assert np.isfinite(jacobian[1]).all()


def _plane(half: float, n: int) -> Array:
    axis = np.linspace(-half, half, n)
    return np.array([[a, b] for a in axis for b in axis])


def test_a_peak_without_correlation_is_the_plain_one() -> None:
    points = _plane(4.0, 41)
    plain = (3.0, 0.2, -0.4, 0.7, 1.3)
    tilted = _values("gaussian2d_corr", points, (*plain, 0.0))
    assert np.abs(tilted - _values("gaussian2d", points, plain)).max() <= 1e-15 * plain[0]


@pytest.mark.parametrize("rho", [-0.95, 0.0, 0.5, 0.95])
def test_the_volume_of_the_correlated_peak(rho: float) -> None:
    """Equal steps over 12 widths each way; the sum of a Gaussian converges faster than any power."""
    amplitude, sigma_x, sigma_y = 1.7, 0.8, 1.4
    n = 401
    unit = _plane(12.0, n)
    y = _values(
        "gaussian2d_corr",
        unit * [sigma_x, sigma_y],
        (amplitude, 0.0, 0.0, sigma_x, sigma_y, rho),
    )
    volume = float(y.sum()) * (24.0 / (n - 1)) ** 2 * sigma_x * sigma_y
    closed = 2.0 * math.pi * amplitude * sigma_x * sigma_y * math.sqrt(1.0 - rho * rho)
    assert volume == pytest.approx(closed, rel=1e-9)


@pytest.mark.parametrize("rho", [-0.95, 0.0, 0.5, 0.95])
def test_the_derivatives_of_the_correlated_peak(rho: float) -> None:
    params = dict(zip(_NAMES["gaussian2d_corr"], (1.7, 0.1, -0.2, 0.8, 1.4, rho), strict=True))
    report = check_jvp("gaussian2d_corr", params, _plane(2.0, 9))
    assert report.passed


def test_the_factory_keeps_the_correlation_inside_its_domain() -> None:
    fixed: dict[str, Any] = dict.fromkeys(_NAMES["gaussian2d_corr"][:5], 1.0)
    rho = gaussian2d_corr("p", rho=0.2, **fixed).parameters["rho"]
    assert (rho.min, rho.max) == (-(1.0 - 1e-6), 1.0 - 1e-6)
    own = gaussian2d_corr("p", rho=0.2, rho_max=0.5, **fixed).parameters["rho"]
    assert (own.min, own.max) == (-(1.0 - 1e-6), 0.5)
    assert (
        json.loads(
            compose([sinusoid("s", amplitude=1, omega=2, phase=0)]).build().model_dump_json(),
        )["schema_version"]
        == "0.1"
    )


@pytest.mark.parametrize("rho", [1.0, -1.0, 1.5, math.inf])
def test_the_factory_refuses_a_start_outside_the_domain_of_the_correlation(rho: float) -> None:
    fixed: dict[str, Any] = dict.fromkeys(_NAMES["gaussian2d_corr"][:5], 1.0)
    with pytest.raises(ValueError, match=r"'rho' = .* is outside its domain"):
        gaussian2d_corr("p", rho=rho, **fixed)
    with pytest.raises(ValueError, match=r"'rho' = .* is outside its domain"):
        gaussian2d_corr("p", rho=rho, rho_vary=False, **fixed)
