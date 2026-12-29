r"""``check_jvp``: fixed directions, degenerate points and a frozen report.

The directions of seed ``0xC0FFEE`` are pinned through the report itself: for a
Gaussian the declared $J v$ of the first direction is
$\sum_i \partial_i f \, L_i u_i$ with the lengths $L_i$ of the report.

Every kernel is checked at one degenerate point: widths of $10^{-6}$ with the
position on a point of the grid, a vanishing asymmetry ``gamma``, or a vanishing
height. At ``tauc`` the threshold ``e_gap`` on a grid point is left out of those
points: the curve has no derivative there, which the last test records.

``split_pearson7`` takes equal exponents at its centre. With unequal ones the
second derivative jumps there by an amount of order one in units of the width, so
the central differences are only good to about $h/12 \approx 5 \times 10^{-7}$,
which is at the tolerance of $10^{-6}$ itself: the verdict would depend on the
direction.
"""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError
from spectrafit_core import ModelType
from spectrafit_core.testing import JvpReport, check_jvp

_SEED = 0xC0FFEE
# First of 10 three-component directions of this seed (amplitude, center, sigma).
_FIRST = np.array([0.5637296579753884, 0.8238783611130295, 0.0585945288287235])


def _grid(start: float, step: float, n: int) -> list[float]:
    return [start + i * step for i in range(n)]


def test_the_first_direction_of_a_seed_is_fixed() -> None:
    x = _grid(-2.0, 0.2, 21)
    params = {"amplitude": 1.5, "center": 0.1, "sigma": 0.8}
    report = check_jvp("gaussian", params, x, seed=_SEED, rtol=1e-15, atol=1e-300)
    lengths = np.array(report.feature_scales)
    seen = 0
    for failure in report.failures:
        if failure.direction != 0:
            continue
        z = (x[failure.point] - 0.1) / 0.8
        shape = np.exp(-0.5 * z * z)
        gradient = np.array([shape, 1.5 * shape * z / 0.8, 1.5 * shape * z * z / 0.8])
        expected = float(gradient @ (lengths * _FIRST))
        assert failure.analytic == pytest.approx(expected, rel=1e-6, abs=1e-12), failure.point
        seen += 1
    assert seen >= 15


_GRID_1D = _grid(-2.0, 0.2, 21)
_GRID_POSITIVE = _grid(0.2, 0.2, 20)
_GRID_2D = [(-1.0 + 0.6 * i, -1.0 + 0.6 * j) for i in range(4) for j in range(4)]
_GRID_HARMONIC = _grid(0.3, 0.1, 23)
_AT = _GRID_1D[10]
_PEAK = {"amplitude": 1.5, "center": _AT, "sigma": 1e-6}
_2D = {"amplitude": 2.0, "sigma_x": 1e-6, "sigma_y": 1e-6}
_EQUAL_RATES = {"amplitude": 1.5, "center": 0.1, "lam1": 0.8, "lam2": 0.8}

DEGENERATE: dict[str, tuple[dict[str, float], list[float] | list[tuple[float, float]]]] = {
    "gaussian": (_PEAK, _GRID_1D),
    "gaussian2d": (_2D | {"center_x": _GRID_2D[5][0], "center_y": _GRID_2D[5][1]}, _GRID_2D),
    "gaussian_nd": (
        {
            "amplitude": 2.0,
            "center_0": _GRID_2D[5][0],
            "center_1": _GRID_2D[5][1],
            "sigma_0": 1e-6,
            "sigma_1": 1e-6,
        },
        _GRID_2D,
    ),
    "lorentzian": (_PEAK, _GRID_1D),
    "voigt": (_PEAK | {"fraction": 0.5}, _GRID_1D),
    "constant": ({"c": 0.0}, _GRID_1D),
    "linear": ({"slope": 0.0, "intercept": -0.71}, _GRID_1D),
    "quadratic": ({"amplitude": 0.0, "center": _AT, "offset": 0.3}, _GRID_1D),
    "arctan_step": (_PEAK, _GRID_1D),
    "tanh_step": (_PEAK, _GRID_1D),
    "erfc_step": (_PEAK, _GRID_1D),
    "pseudo_voigt": (_PEAK | {"fraction": 0.5}, _GRID_1D),
    "fano": ({"amplitude": 1.0, "center": _AT, "gamma": 1e-6, "q": 2.0}, _GRID_1D),
    "double_exponential": ({"A1": 0.0, "lam1": 0.5, "A2": 1.0, "lam2": 1.5}, _GRID_1D),
    "true_voigt": (_PEAK | {"gamma": 1e-6}, _GRID_1D),
    "skewed_gaussian": (_PEAK | {"gamma": 1e-6}, _GRID_1D),
    "exp_gaussian": (_PEAK | {"gamma": 1e-6}, _GRID_1D),
    "doniach_sunjic": (_PEAK | {"gamma": 1e-6}, _GRID_1D),
    "log_normal": ({"amplitude": 1.5, "center": 1.0, "sigma": 1e-6}, _GRID_POSITIVE),
    "pearson7": (_PEAK | {"m": 2.5}, _GRID_1D),
    "split_gaussian": (
        {"amplitude": 2.0, "center": _AT, "sigma_l": 1e-6, "sigma_r": 1e-6},
        _GRID_1D,
    ),
    "moffat": (_PEAK | {"beta": 2.5}, _GRID_1D),
    "students_t": (_PEAK | {"nu": 3.0}, _GRID_1D),
    "split_pearson7": (
        {"amplitude": 2.0, "center": _AT, "sigma_l": 1e-6, "sigma_r": 1e-6, "m_l": 2.0, "m_r": 2.0},
        _GRID_1D,
    ),
    "breit_wigner": (_PEAK | {"q": 1.7}, _GRID_1D),
    "asym_ir": (_PEAK | {"k": 1.0}, _GRID_1D),
    "harmonic_ir": (_PEAK | {"center": _GRID_HARMONIC[11]}, _GRID_HARMONIC),
    "tauc": ({"amplitude": 0.0, "e_gap": 1.0, "exponent": 0.5}, _grid(1.2, 0.1, 19)),
    "cauchy_dispersion": ({"a": 0.0, "b": 0.3, "c": 0.1}, _GRID_POSITIVE),
    "kww": ({"amplitude": 0.0, "tau": 1.0, "beta": 0.7}, _GRID_POSITIVE),
    "saturating_exponential": ({"amplitude": 0.0, "rate": 0.5}, _GRID_POSITIVE),
    "power_saturation": ({"amplitude": 0.0, "rate": 3.9e-4}, _grid(0.0, 50.0, 21)),
    "power_law_offset": (
        {"amplitude": 0.0, "offset": 46.74, "shape": 0.9322},
        _grid(7.0, 13.0, 21),
    ),
    "mgh09_rational": (
        {"amplitude": 0.0, "num_lin": 0.19, "den_lin": 0.12, "den_const": 0.14},
        _grid(0.0625, 4.0, 21),
    ),
    "poly2d": (
        dict.fromkeys(("c_0_0", "c_1_0", "c_0_1", "c_1_1", "c_0_2"), 0.0)
        | dict.fromkeys(("c_3_0", "c_2_1", "c_1_2", "c_0_3"), 0.0)
        | {"c_2_0": 0.4, "x_min": 7099.0, "x_max": 7101.0, "y_min": -1.0, "y_max": 1.0},
        [(7100.0 + x, y) for x, y in _GRID_2D],
    ),
    "chebyshev": (
        {"c0": 0.0, "c1": -0.4, "c2": 0.0, "x_min": 7100.0, "x_max": 7101.0},
        _grid(7100.0, 0.05, 21),
    ),
    "bspline": (
        {
            "c0": 0.0,
            "c1": -0.4,
            "c2": 0.0,
            "c3": 0.3,
            "c4": 0.0,
            "t0": -2.0,
            "t1": -1.95,
            "t2": 2.0,
        },
        _grid(-1.9, 0.19, 21),
    ),
    "polynomial2": ({"c0": 0.0, "c1": -0.4, "c2": 0.3, "x0": _AT}, _GRID_1D),
    "rational_cubic": (
        {"a0": 0.0, "a1": 0.3, "a2": 0.15, "a3": 0.02, "b1": 0.05, "b2": 0.02, "b3": 0.001},
        _GRID_1D,
    ),
    "generalised_logistic": (
        {"amplitude": 0.0, "shift": 1.2, "rate": 0.4, "shape": 1.4},
        _GRID_1D,
    ),
    "exp_over_linear": (
        {"rate": 0.0, "lin_const": 5.1653291286e-03, "lin_slope": 1.2150007096e-02},
        _grid(0.5, 0.275, 21),
    ),
    "pci_approx": (_PEAK | {"center": 0.1, "sigma": 0.8, "asymmetry": 0.0}, _GRID_1D),
    "exp_conv_exp": (_EQUAL_RATES, _grid(-1.0, 0.4, 21)),
    "exp_conv_exp_step": (_EQUAL_RATES, _grid(-1.0, 0.4, 21)),
    "kinetic_species": (
        {
            "amplitude_0": 1.5,
            "amplitude_1": -0.7,
            "k_0_1": 1.0,
            "k_1": 1e-12,
            "population_0": 1.0,
            "population_1": 0.0,
            "center": 0.1,
            "sigma": 0.0,
        },
        _grid(-1.0, 0.4, 21),
    ),
    "irf_exp": ({"amplitude": 1.5, "center": 0.1, "sigma": 0.0, "tau": 0.8}, _grid(-1.0, 0.4, 21)),
    "exp_gaussian_left": (_PEAK | {"gamma": 1e-6}, _GRID_1D),
    "exp_gaussian_step": (_PEAK | {"gamma": 1e-6}, _GRID_1D),
    "hill": ({"amplitude": 2.0, "x_half": 1.45, "n": 0.0}, _GRID_POSITIVE),
    "logarithmic": ({"amplitude": 0.0, "x_off": 0.55}, _GRID_POSITIVE),
    "reference": ({"amplitude": 0.0, "shift": 0.13}, _grid(-2.04, 0.2, 21)),
    "sinusoid": ({"amplitude": 1.2, "omega": 0.0, "phase": 0.4}, _GRID_1D),
    "gaussian2d_corr": (
        _2D | {"center_x": 0.5, "center_y": -0.5, "sigma_x": 1.0, "sigma_y": 1.5, "rho": -0.95},
        _GRID_2D,
    ),
}


def test_every_kernel_has_a_degenerate_point() -> None:
    # `check_jvp` refuses the one whose curve has the tolerance of a solver.
    assert set(DEGENERATE) == {kind.value for kind in ModelType} - {"kinetic_ode"}


@pytest.mark.parametrize("kind", DEGENERATE)
def test_kernel_passes_at_its_degenerate_point(kind: str) -> None:
    params, x = DEGENERATE[kind]
    report = check_jvp(kind, params, x, seed=_SEED)
    assert report.passed, (report.worst_rel_err, report.failures[:1])


def test_tauc_has_no_derivative_at_its_threshold() -> None:
    """If this starts to pass, the point belongs in ``DEGENERATE``."""
    x = _grid(0.5, 0.1, 19)
    report = check_jvp("tauc", {"amplitude": 1.0, "e_gap": x[5], "exponent": 0.5}, x, seed=_SEED)
    assert not report.passed
    assert {failure.point for failure in report.failures} == {5}


def test_the_report_is_frozen() -> None:
    report = check_jvp("constant", {"c": 1.0}, [0.0])
    assert JvpReport.model_config["frozen"] is True
    attribute = "passed"
    with pytest.raises(ValidationError, match="frozen"):
        setattr(report, attribute, False)


def test_the_convolved_decays_have_no_derivative_at_the_onset() -> None:
    """If this starts to pass, the point belongs in ``DEGENERATE``."""
    x = _grid(0.5, 0.1, 19)
    params = {"amplitude": 1.0, "center": x[5], "lam1": 1.5, "lam2": 0.6}
    report = check_jvp("exp_conv_exp", params, x, seed=_SEED)
    assert {failure.point for failure in report.failures} == {5}
