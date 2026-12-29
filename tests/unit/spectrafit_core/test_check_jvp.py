r"""``spectrafit_core.testing.check_jvp`` on every built-in kernel and at its boundary.

Every kernel of [`ModelType`][spectrafit_core.ModelType] is checked at a typical
point: the parameter values and coordinate grid of the kernel's recipe in
``crates/spectrafit-models/tests/jacobian_self_consistency.rs`` (chosen inside the
smooth region of each kernel). A Moffat, a Student-t and a Pearson VII are also checked
at position 7100 with widths 1 and 0.01 and at position 0 with width $10^{-4}$, where a
step taken from the parameter value is off by many widths or collapses.

The kit's reference is compared with closed forms written out here, e.g. for Moffat
$M = A\,(z^2 + 1)^{-\beta}$, $z = (x - c)/\sigma$. The directions are regenerated from
SplitMix64 (Steele, Lea and Flood 2014) in this file, scaled with the kernel's lengths.
The reference is limited by rounding, about $\epsilon \max|f| / h \approx 4 \times 10^{-11}
\max|f|$. No Python call can replace a kernel's derivative, so a wrong one is planted on the
Python side: the pass rule of the kit, applied to the closed form with a position derivative
off by $10^{-3}$, must reject it against the kit's own references. The Rust test
``a_narrow_moffat_far_from_zero_passes_and_a_planted_error_fails`` plants the same error in
a kernel.
"""

from __future__ import annotations

import json
from collections.abc import Callable

import numpy as np
import pytest
from spectrafit_core import ModelType, _core
from spectrafit_core.exceptions import ParseError, SpecError
from spectrafit_core.testing import JvpFailure, JvpReport, check_jvp

Point = tuple[float, ...]


def _sweep(start: float, step: float, n: int) -> list[float]:
    return [start + i * step for i in range(n)]


_GRID_2D = [(-1.0 + 0.6 * i, -1.0 + 0.6 * j) for i in range(4) for j in range(4)]

# The curve of ``kinetic_ode`` has the tolerance of a solver; its derivatives are compared with closed
# solutions in crates/spectrafit-models/tests/kinetic_ode.rs.
_KINDS = [kind for kind in ModelType if kind is not ModelType.KINETIC_ODE]

TYPICAL: dict[ModelType, tuple[dict[str, float], list[float] | list[Point]]] = {
    ModelType.GAUSSIAN: ({"amplitude": 1.5, "center": 0.0, "sigma": 0.8}, _sweep(-2.0, 0.2, 21)),
    ModelType.GAUSSIAN2D: (
        {"amplitude": 2.0, "center_x": 0.5, "center_y": -0.5, "sigma_x": 1.0, "sigma_y": 1.5},
        _GRID_2D,
    ),
    ModelType.GAUSSIAN_ND: (
        {"amplitude": 2.0, "center_0": 0.5, "center_1": -0.5, "sigma_0": 1.0, "sigma_1": 1.5},
        _GRID_2D,
    ),
    ModelType.LORENTZIAN: ({"amplitude": 1.5, "center": 0.0, "sigma": 0.8}, _sweep(-2.0, 0.2, 21)),
    ModelType.VOIGT: (
        {"amplitude": 1.5, "center": 0.0, "sigma": 0.8, "fraction": 0.5},
        _sweep(-2.0, 0.2, 21),
    ),
    ModelType.CONSTANT: ({"c": 3.41}, _sweep(-2.0, 0.4, 11)),
    ModelType.LINEAR: ({"slope": 1.42, "intercept": -0.71}, _sweep(-2.0, 0.2, 21)),
    ModelType.QUADRATIC: ({"amplitude": 1.5, "center": 0.5, "offset": 0.3}, _sweep(-2.0, 0.2, 21)),
    ModelType.ARCTAN_STEP: ({"amplitude": 2.0, "center": 0.5, "sigma": 0.8}, _sweep(-2.0, 0.2, 21)),
    ModelType.TANH_STEP: ({"amplitude": 1.5, "center": 0.3, "sigma": 0.7}, _sweep(-2.0, 0.2, 21)),
    ModelType.ERFC_STEP: ({"amplitude": 1.5, "center": 0.41, "sigma": 0.8}, _sweep(-2.0, 0.2, 21)),
    ModelType.PSEUDO_VOIGT: (
        {"amplitude": 1.5, "center": 0.0, "sigma": 0.8, "fraction": 0.5},
        _sweep(-2.0, 0.2, 21),
    ),
    ModelType.CHEBYSHEV: (
        {"c0": 0.7, "c1": -1.2, "c2": 0.8, "x_min": -1.9, "x_max": 1.6},
        _sweep(-2.0, 0.2, 21),
    ),
    # Three knots and no point on one of them.
    ModelType.BSPLINE: (
        {"c0": 0.7, "c1": -1.2, "c2": 0.8, "c3": 1.5, "c4": 0.3, "t0": -1.9, "t1": 0.13, "t2": 1.7},
        _sweep(-2.0, 0.2, 21),
    ),
    ModelType.POLY2D: (
        {
            "c_0_0": 0.7,
            "c_1_0": -1.2,
            "c_0_1": 0.8,
            "c_2_0": 1.5,
            "c_1_1": 0.3,
            "c_0_2": -0.6,
            "c_3_0": 0.9,
            "c_2_1": 0.4,
            "c_1_2": -1.1,
            "c_0_3": 0.5,
            "x_min": -0.9,
            "x_max": 0.7,
            "y_min": -1.3,
            "y_max": 1.6,
        },
        _GRID_2D,
    ),
    ModelType.FANO: (
        {"amplitude": 1.0, "center": 0.1, "gamma": 0.5, "q": 2.0},
        _sweep(-2.0, 0.2, 21),
    ),
    ModelType.DOUBLE_EXPONENTIAL: (
        {"A1": 2.0, "lam1": 0.5, "A2": 1.0, "lam2": 1.5},
        _sweep(0.0, 0.25, 21),
    ),
    ModelType.TRUE_VOIGT: (
        {"amplitude": 1.5, "center": 0.0, "sigma": 0.8, "gamma": 0.6},
        _sweep(-1.5, 0.15, 21),
    ),
    ModelType.SKEWED_GAUSSIAN: (
        {"amplitude": 1.5, "center": 0.5, "sigma": 0.8, "gamma": 1.5},
        _sweep(-1.0, 0.15, 21),
    ),
    ModelType.EXP_GAUSSIAN: (
        {"amplitude": 2.0, "center": 0.5, "sigma": 1.0, "gamma": 0.8},
        _sweep(-1.0, 0.275, 21),
    ),
    ModelType.DONIACH: (
        {"amplitude": 1.5, "center": 0.1, "sigma": 0.8, "gamma": 0.15},
        _sweep(-2.0, 0.2, 21),
    ),
    ModelType.LOG_NORMAL: ({"amplitude": 1.5, "center": 1.0, "sigma": 0.5}, _sweep(0.2, 0.2, 20)),
    ModelType.PEARSON7: (
        {"amplitude": 1.5, "center": 0.1, "sigma": 0.8, "m": 2.5},
        _sweep(-2.0, 0.2, 21),
    ),
    ModelType.SPLIT_GAUSSIAN: (
        {"amplitude": 2.0, "center": 0.3, "sigma_l": 0.6, "sigma_r": 1.0},
        _sweep(-2.0, 0.2, 21),
    ),
    ModelType.MOFFAT: (
        {"amplitude": 1.0, "center": 0.0, "sigma": 0.5, "beta": 2.5},
        _sweep(-2.0, 0.2, 21),
    ),
    ModelType.STUDENTS_T: (
        {"amplitude": 1.0, "center": 0.0, "sigma": 0.5, "nu": 3.0},
        _sweep(-2.0, 0.2, 21),
    ),
    ModelType.SPLIT_PEARSON7: (
        {"amplitude": 2.0, "center": 0.3, "sigma_l": 0.6, "sigma_r": 1.0, "m_l": 2.0, "m_r": 3.0},
        _sweep(-2.0, 0.2, 21),
    ),
    ModelType.BREIT_WIGNER: (
        {"amplitude": 2.0, "center": 1.5, "sigma": 1.0, "q": 1.7},
        _sweep(-2.0, 0.3, 21),
    ),
    ModelType.ASYM_IR: (
        {"amplitude": 2.0, "center": 1.0, "sigma": 0.8, "k": 1.0},
        _sweep(-0.5, 0.2, 16),
    ),
    ModelType.HARMONIC_IR: ({"amplitude": 1.0, "center": 1.5, "sigma": 0.5}, _sweep(0.3, 0.1, 23)),
    ModelType.TAUC: ({"amplitude": 1.0, "e_gap": 1.0, "exponent": 0.5}, _sweep(1.2, 0.1, 19)),
    ModelType.CAUCHY_DISPERSION: ({"a": 1.5, "b": 0.3, "c": 0.1}, _sweep(0.2, 0.1, 19)),
    ModelType.KWW: ({"amplitude": 2.0, "tau": 1.0, "beta": 0.7}, _sweep(0.1, 0.1, 20)),
    ModelType.SATURATING_EXPONENTIAL: ({"amplitude": 3.0, "rate": 0.5}, _sweep(0.0, 0.25, 21)),
    ModelType.POWER_SATURATION: ({"amplitude": 338.0, "rate": 3.9e-4}, _sweep(0.0, 50.0, 21)),
    ModelType.POWER_LAW_OFFSET: (
        {"amplitude": -2523.5, "offset": 46.74, "shape": 0.9322},
        _sweep(7.0, 13.0, 21),
    ),
    ModelType.MGH09_RATIONAL: (
        {
            "amplitude": 1.9280693458e-01,
            "num_lin": 1.9128232873e-01,
            "den_lin": 1.2305650693e-01,
            "den_const": 1.3606233068e-01,
        },
        _sweep(0.0625, 4.0, 21),
    ),
    ModelType.POLYNOMIAL2: ({"c0": 1.5, "c1": -0.4, "c2": 0.3, "x0": 2.0}, _sweep(-4.0, 0.6, 21)),
    ModelType.RATIONAL_CUBIC: (
        {"a0": 1.2, "a1": 0.3, "a2": 0.15, "a3": 0.02, "b1": 0.05, "b2": 0.02, "b3": 0.001},
        _sweep(-4.0, 0.6, 21),
    ),
    ModelType.GENERALISED_LOGISTIC: (
        {"amplitude": 2.5, "shift": 1.2, "rate": 0.4, "shape": 1.4},
        _sweep(-4.0, 0.6, 21),
    ),
    ModelType.EXP_OVER_LINEAR: (
        {"rate": 1.6657666537e-01, "lin_const": 5.1653291286e-03, "lin_slope": 1.2150007096e-02},
        _sweep(0.5, 0.275, 21),
    ),
    ModelType.PCI_APPROX: (
        {"amplitude": 1.5, "center": 0.1, "sigma": 0.8, "asymmetry": 0.7},
        _sweep(-2.0, 0.2, 21),
    ),
    # The onset lies between two points; the slope jumps there.
    ModelType.EXP_CONV_EXP: (
        {"amplitude": 1.5, "center": 0.1, "lam1": 1.7, "lam2": 0.6},
        _sweep(-1.0, 0.4, 21),
    ),
    ModelType.EXP_CONV_EXP_STEP: (
        {"amplitude": 1.5, "center": 0.1, "lam1": 1.7, "lam2": 0.6},
        _sweep(-1.0, 0.4, 21),
    ),
    ModelType.KINETIC_SPECIES: (
        {
            "amplitude_0": 1.5,
            "amplitude_1": -0.7,
            "k_0_1": 1.3,
            "k_1": 0.4,
            "population_0": 1.0,
            "population_1": 0.3,
            "center": 0.2,
            "sigma": 0.3,
        },
        _sweep(-1.0, 0.4, 21),
    ),
    ModelType.IRF_EXP: (
        {"amplitude": 2.0, "center": 0.5, "sigma": 0.6, "tau": 1.7},
        _sweep(-1.9, 0.275, 21),
    ),
    ModelType.EXP_GAUSSIAN_LEFT: (
        {"amplitude": 2.0, "center": 0.5, "sigma": 1.0, "gamma": 0.8},
        _sweep(-1.9, 0.275, 21),
    ),
    ModelType.EXP_GAUSSIAN_STEP: (
        {"amplitude": 2.0, "center": 0.5, "sigma": 1.0, "gamma": 0.8},
        _sweep(-1.9, 0.275, 21),
    ),
    ModelType.HILL: ({"amplitude": 2.0, "x_half": 1.45, "n": 1.8}, _sweep(0.2, 0.2, 21)),
    ModelType.LOGARITHMIC: ({"amplitude": 2.0, "x_off": 0.55}, _sweep(0.2, 0.2, 21)),
    # The example curve of the bare name; no point near one of its table, where the curvature jumps.
    ModelType.REFERENCE: ({"amplitude": 1.5, "shift": 0.13}, _sweep(-2.04, 0.2, 21)),
    ModelType.SINUSOID: ({"amplitude": 1.2, "omega": 3.1, "phase": 0.4}, _sweep(-1.95, 0.2, 21)),
    ModelType.GAUSSIAN2D_CORR: (
        {
            "amplitude": 2.0,
            "center_x": 0.5,
            "center_y": -0.5,
            "sigma_x": 1.0,
            "sigma_y": 1.5,
            "rho": 0.95,
        },
        _GRID_2D,
    ),
}


def test_every_kernel_has_a_typical_point() -> None:
    assert set(TYPICAL) == set(_KINDS)


@pytest.mark.parametrize("kind", _KINDS, ids=[k.value for k in _KINDS])
def test_kernel_passes_at_a_typical_point(kind: ModelType) -> None:
    params, x = TYPICAL[kind]
    report = check_jvp(kind, params, x)
    assert report.n_checked == len(x) * 10
    assert report.passed, (
        f"{kind.value}: worst relative error {report.worst_rel_err:.3e}, "
        f"{len(report.failures)} of {report.n_checked} failed, first {report.failures[0]}"
    )


def _splitmix64(state: int) -> tuple[int, int]:
    """One SplitMix64 step: (new state, output)."""
    mask = (1 << 64) - 1
    state = (state + 0x9E3779B97F4A7C15) & mask
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    return state, z ^ (z >> 31)


def _directions(seed: int, n: int, dim: int) -> list[np.ndarray]:
    state, out = seed, []
    while len(out) < n:
        comps = []
        for _ in range(dim):
            state, z = _splitmix64(state)
            comps.append(2.0 * ((z >> 11) * 2.0**-53) - 1.0)
        v = np.array(comps)
        norm = float(np.linalg.norm(v))
        if norm > 1e-3:
            out.append(v / norm)
    return out


def _moved_directions(p: np.ndarray, lengths: np.ndarray) -> list[np.ndarray]:
    """The directions of seed 0 in units of the lengths, rounded to steps ``p`` can make."""
    half = 0.5 * np.finfo(float).eps ** (1.0 / 3.0)
    moved = []
    for u in _directions(0, 10, len(p)):
        step = half * lengths * np.abs(u)
        moved.append(np.copysign((np.abs(p) + step) - np.abs(p), u) / half)
    return moved


def _moffat_grad(x: float, a: float, c: float, s: float, b: float) -> np.ndarray:
    r"""Closed-form $\nabla_{(A, c, \sigma, \beta)} M$, $M = A (z^2 + 1)^{-\beta}$."""
    z = (x - c) / s
    u = z * z + 1.0
    m = a * u**-b
    d_c = m * b * 2.0 * z / (s * u)
    return np.array([u**-b, d_c, d_c * z, -m * np.log(u)])


def _pearson7_grad(x: float, a: float, c: float, s: float, m: float) -> np.ndarray:
    r"""Closed-form $\nabla_{(A, c, \sigma, m)} P$, $P = A B^{-m}$, $B = 1 + z^2 (2^{1/m} - 1)$."""
    z = (x - c) / s
    k = 2.0 ** (1.0 / m) - 1.0
    base = 1.0 + z * z * k
    f = a * base**-m
    d_c = f * m * 2.0 * z * k / (s * base)
    d_m = f * (-np.log(base) + z * z * 2.0 ** (1.0 / m) * np.log(2.0) / (m * base))
    return np.array([base**-m, d_c, d_c * z, d_m])


def _students_t_grad(x: float, a: float, c: float, s: float, n: float) -> np.ndarray:
    r"""Closed-form $\nabla_{(A, c, \sigma, \nu)} S$, $S = A (1 + z^2/\nu)^{-(\nu + 1)/2}$."""
    z = (x - c) / s
    k = (n + 1.0) / 2.0
    base = 1.0 + z * z / n
    f = a * base**-k
    d_c = f * k * 2.0 * z / (n * s * base)
    d_n = f * (k * z * z / (n * n * base) - 0.5 * np.log(base))
    return np.array([base**-k, d_c, d_c * z, d_n])


CLOSED_FORMS = {
    ModelType.MOFFAT: (_moffat_grad, "beta", 1.5),
    ModelType.STUDENTS_T: (_students_t_grad, "nu", 3.0),
    ModelType.PEARSON7: (_pearson7_grad, "m", 1.8),
}
LOCATIONS = [(7100.0, 0.01), (7100.0, 1.0), (0.0, 1e-4), (0.0, 1.0)]


def _located(kind: ModelType, center: float, width: float) -> tuple[dict[str, float], list[float]]:
    _, name, exponent = CLOSED_FORMS[kind]
    params = {"amplitude": 2.5, "center": center, "sigma": width, name: exponent}
    return params, [center + 0.2 * i * width for i in range(-20, 21)]


@pytest.mark.parametrize(("center", "width"), LOCATIONS)
@pytest.mark.parametrize("kind", sorted(CLOSED_FORMS))
def test_a_peak_passes_at_any_position_and_width(
    kind: ModelType,
    center: float,
    width: float,
) -> None:
    params, x = _located(kind, center, width)
    report = check_jvp(kind, params, x)
    assert report.passed, (report.worst_rel_err, report.failures[:1])


@pytest.mark.parametrize(("center", "width"), LOCATIONS)
@pytest.mark.parametrize("kind", sorted(CLOSED_FORMS))
def test_reference_accepts_the_closed_form_and_rejects_a_planted_error(
    kind: ModelType,
    center: float,
    width: float,
) -> None:
    """A relative error of 1e-3 in the position derivative fails at almost every entry."""
    params, x = _located(kind, center, width)
    # A tolerance below the rounding of the reference reports (almost) every entry.
    report = check_jvp(kind, params, x, rtol=1e-15, atol=1e-300)
    assert len(report.failures) > 0.9 * report.n_checked
    p = np.array(list(params.values()))
    dirs = _moved_directions(p, np.array(report.feature_scales))
    grad, _, _ = CLOSED_FORMS[kind]
    atol = 1e-10 * params["amplitude"]
    rejected = 0
    for f in report.failures:
        exact = grad(x[f.point], *p)
        planted = exact * [1.0, 1.001, 1.0, 1.0]
        tolerance = max(1e-6 * abs(f.reference), atol)
        assert abs(float(exact @ dirs[f.direction]) - f.reference) <= tolerance, f
        rejected += abs(float(planted @ dirs[f.direction]) - f.reference) > tolerance
    assert rejected > 0.9 * len(report.failures)


_WITH_POSITION = {
    kind: names
    for kind, (params, _x) in TYPICAL.items()
    if (names := [n for n in params if n.startswith("center") or n == "e_gap"])
    # The vertex of a parabola has no width.
    and kind is not ModelType.QUADRATIC
}


@pytest.mark.parametrize("kind", sorted(_WITH_POSITION))
def test_a_position_has_the_length_of_the_width_and_not_of_its_value(kind: ModelType) -> None:
    """The length of a position lies near the width, and at position 7100 it is the same."""
    params, x = TYPICAL[kind]

    def lengths(values: dict[str, float]) -> dict[str, float]:
        report = check_jvp(kind, values, x[:1])
        return dict(zip(report.param_names, report.feature_scales, strict=True))

    widths = [abs(v) for n, v in params.items() if n.startswith("sigma")] or [
        params.get("gamma", 1.0),
    ]
    for name in _WITH_POSITION[kind]:
        length = lengths(params)[name]
        assert 0.3 * min(widths) <= length <= 2.0 * max(widths)
        if kind is ModelType.LOG_NORMAL:
            # A width in ln(x) is a width in x that grows with the position.
            length *= 7100.0 / params[name]
        assert lengths(params | {name: 7100.0})[name] == pytest.approx(length, rel=1e-15)


def test_report_is_reproducible_and_seed_dependent() -> None:
    params, x = TYPICAL[ModelType.LORENTZIAN]
    a = check_jvp("lorentzian", params, x, rtol=1e-12)
    assert a == check_jvp(ModelType.LORENTZIAN, params, x, rtol=1e-12)
    b = check_jvp("lorentzian", params, x, rtol=1e-12, seed=1)
    assert a.worst_rel_err != b.worst_rel_err
    assert isinstance(a, JvpReport)
    assert all(isinstance(f, JvpFailure) for f in a.failures)
    assert a.kind is ModelType.LORENTZIAN
    assert isinstance(a.core_sha, str)
    assert a.core_sha


def test_settings_reach_the_engine() -> None:
    params, x = TYPICAL[ModelType.GAUSSIAN]
    report = check_jvp("gaussian", params, x, n_directions=3, atol=1e-9)
    assert report.n_checked == len(x) * 3
    assert report.atol == 1e-9
    default = check_jvp("gaussian", params, x)
    assert default.atol == pytest.approx(1e-10 * 1.5, rel=1e-12)


def test_a_one_column_array_equals_a_flat_sequence() -> None:
    params, x = TYPICAL[ModelType.GAUSSIAN]
    flat = check_jvp("gaussian", params, x)
    column = check_jvp("gaussian", params, np.asarray(x)[:, np.newaxis])
    assert flat == column


GAUSS = {"amplitude": 1.0, "center": 0.0, "sigma": 0.5}
X2 = [0.0, 0.5]
Call = Callable[[], JvpReport]


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: check_jvp("no_such_kernel", GAUSS, X2), "no_such_kernel"),
        (
            lambda: check_jvp("gaussian", GAUSS | {"center": float("nan")}, X2),
            "parameter 'center' is not finite",
        ),
        (lambda: check_jvp("gaussian", GAUSS, [0.0, float("inf")]), "point 1 coordinate 0"),
        (lambda: check_jvp("gaussian", GAUSS, np.zeros((2, 2, 2))), "got 3-D"),
        (lambda: check_jvp("gaussian", GAUSS, X2, seed=-1), "seed must be in"),
        (lambda: check_jvp("gaussian", GAUSS, X2, seed=2**64), "seed must be in"),
    ],
)
def test_python_side_rejections(call: Call, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        call()


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (
            lambda: check_jvp("gaussian", {"amplitude": 1.0, "center": 0.0}, X2),
            r"missing \[sigma\]",
        ),
        (lambda: check_jvp("gaussian", GAUSS | {"w": 1.0}, X2), r"unexpected \[w\]"),
        (lambda: check_jvp("gaussian", GAUSS, []), "at least one point"),
        (
            lambda: check_jvp("gaussian", GAUSS, [[0.0, 1.0]]),
            "point 0 has 2 coordinates; kernel 'gaussian' takes 1",
        ),
        (
            lambda: check_jvp("gaussian", GAUSS, X2, n_directions=0),
            "n_directions must be between 1 and 10000, got 0",
        ),
        (
            lambda: check_jvp("gaussian", GAUSS, X2, n_directions=10**12),
            "n_directions must be between 1 and 10000, got 1000000000000",
        ),
        (
            lambda: check_jvp("gaussian", GAUSS, X2, n_directions=2**62),
            f"n_directions must be between 1 and 10000, got {2**62}",
        ),
        (lambda: check_jvp("gaussian", GAUSS, X2, rtol=0.0), "rtol must be positive"),
        (lambda: check_jvp("gaussian", GAUSS, X2, atol=0.0), "atol must be positive"),
    ],
)
def test_engine_rejections(call: Call, match: str) -> None:
    with pytest.raises(SpecError, match=match):
        call()


def test_largest_direction_count_runs() -> None:
    report = check_jvp("gaussian", GAUSS, [0.3], n_directions=10_000)
    assert report.n_checked == 10_000
    assert report.passed


def test_binding_input_is_strict() -> None:
    params = json.dumps({"amplitude": 1.0, "center": 0.0, "sigma": 0.5})
    points = json.dumps([[0.0], [0.5]])
    with pytest.raises(ParseError, match="unknown field"):
        _core.check_jvp("gaussian", params, points, json.dumps({"n_direction": 3}))
    with pytest.raises(ParseError, match="expected a map"):
        _core.check_jvp("gaussian", params, points, "[3, 7, 1e-3, null]")
    with pytest.raises(ParseError, match="duplicate parameter key 'sigma'"):
        _core.check_jvp(
            "gaussian",
            '{"amplitude": 1.0, "center": 0.0, "sigma": 0.5, "sigma": 0.6}',
            points,
            "{}",
        )
    report = json.loads(_core.check_jvp("gaussian", params, points, "{}"))
    assert report["n_checked"] == 20
    assert report["passed"] is True


def test_non_finite_numbers_are_named_in_the_report() -> None:
    """``sigma = 0`` makes the kernel non-finite; the report carries the strings, not ``null``."""
    raw = _core.check_jvp(
        "gaussian",
        json.dumps({"amplitude": 1.0, "center": 0.0, "sigma": 0.0}),
        json.dumps([[0.0], [0.5]]),
        "{}",
    )
    assert "null" not in raw
    report = JvpReport.model_validate_json(raw)
    assert not report.passed
    assert report.worst_rel_err == float("inf")


def test_a_curve_with_the_tolerance_of_a_solver_is_refused() -> None:
    names = ("amplitude_0", "k_0_0_to", "population_0", "center", "rtol", "atol")
    with pytest.raises(ValueError, match="check_jvp does not support 'kinetic_ode'"):
        check_jvp("kinetic_ode", dict.fromkeys(names, 0.1), [1.0])
