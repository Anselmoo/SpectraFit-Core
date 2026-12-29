r"""The ``true_voigt`` kernel against mpmath values and against central differences.

``faddeeva_reference.csv`` holds 50-digit mpmath values of $w(z)$ and $w'(z)$,
among them points of the ten benchmark cases with a ``true_voigt`` component
(a subsample of each x grid). With $z = ((x - c) + i\gamma)/(\sigma\sqrt2)$ and
$z_0 = i\gamma/(\sigma\sqrt2)$ the kernel is
$f = A\,\mathrm{Re}\,w(z) / \mathrm{Re}\,w(z_0)$, and its four derivatives
follow from $w'$ by the chain rule. Bounds: value
$|\Delta f| \le 10^{-12}|f| + 10^{-15}A$; each Jacobian column
$|\Delta J| \le 10^{-9}|J| + 10^{-13}\max|J_\mathrm{col}|$.

The sweep over $\pm 8\sigma$ compares the Jacobian with central differences of
the kernel values to $10^{-7}$ of the column maximum. The difference has a
truncation error of order $\epsilon^{2/3} \approx 4 \times 10^{-11}$ and a
rounding error of order $10^{-13}/\epsilon^{1/3} \approx 2 \times 10^{-8}$, so
the bound can be met.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from oracles.cases import build_catalog
from spectrafit_core import _core

Array = npt.NDArray[np.float64]

_TABLE = Path(__file__).parents[2] / "crates/spectrafit-models/tests/data/faddeeva_reference.csv"
_CASES = (
    "CX-006",
    "CX-007",
    "CX-008",
    "CX-009",
    "CX-010",
    "LS-001",
    "LS-006",
    "LS-007",
    "LS-008",
    "LS-009",
)
_POINTS_PER_COMPONENT = 25
_NAMES = ("amplitude", "center", "sigma", "gamma")


@cache
def _reference() -> dict[complex, tuple[complex, complex]]:
    table = {}
    for line in _TABLE.read_text(encoding="utf-8").splitlines():
        if not line.startswith("#"):
            zr, zi, re_w, im_w, re_dw, im_dw = map(float, line.split(","))
            table[complex(zr, zi)] = (complex(re_w, im_w), complex(re_dw, im_dw))
    return table


def _exact(x: Array, z: list[complex], z0: complex, a: float, sigma: float) -> tuple[Array, Array]:
    """Kernel values and Jacobian columns assembled from the table."""
    table = _reference()
    w = np.array([table[p][0] for p in z])
    dw = np.array([table[p][1] for p in z])
    zz = np.array(z)
    v0, dv0 = table[z0][0].real, table[z0][1]
    scale = sigma * np.sqrt(2.0)
    value = a * w.real / v0
    d_a = w.real / v0
    d_c = a / v0 * (-dw / scale).real
    d_s = a * ((-dw * zz / sigma).real / v0 - w.real * (-dv0 * z0 / sigma).real / v0**2)
    d_g = a * ((1j * dw / scale).real / v0 - w.real * (1j * dv0 / scale).real / v0**2)
    assert x.size == value.size
    return value, np.column_stack([d_a, d_c, d_s, d_g])


def _kernel(x: Array, params: dict[str, float]) -> tuple[Array, Array]:
    graph = {
        "schema_version": "0.1",
        "expr_edges": [],
        "nodes": [
            {
                "id": "v",
                "model_type": "true_voigt",
                "parameters": {
                    k: {"value": v, "vary": True, "min": None, "max": None}
                    for k, v in params.items()
                },
            },
        ],
    }
    flat = {f"v.{k}": v for k, v in params.items()}
    data = {"x": [[float(v)] for v in x], "y": [0.0] * x.size}
    value = _core.evaluate(json.dumps(graph), json.dumps(flat), json.dumps(data))
    _, jac = _core.kernel_jacobian("true_voigt", json.dumps(params), x)
    return np.array(json.loads(value)), np.asarray(jac)


def _value_excess(got: Array, want: Array, amplitude: float) -> float:
    return float(np.max(np.abs(got - want) - 1e-12 * np.abs(want) - 1e-15 * abs(amplitude)))


def _column_excess(got: Array, want: Array) -> float:
    bound = 1e-9 * np.abs(want) + 1e-13 * np.abs(want).max(axis=0)
    return float(np.max(np.abs(got - want) - bound))


@pytest.mark.parametrize("case_id", _CASES)
def test_kernel_matches_mpmath_on_the_benchmark_cases(case_id: str) -> None:
    spec = next(case.spec for case in build_catalog() if case.id == case_id)
    grid = np.linspace(spec.x_min, spec.x_max, spec.n_points)
    x = np.ascontiguousarray(grid[:: max(1, grid.size // _POINTS_PER_COMPONENT)])
    components = [c for c in spec.components if c.model == "true_voigt"]
    assert components
    for comp in components:
        params = {name: float(getattr(comp, name)) for name in _NAMES}
        s2 = comp.sigma * np.sqrt(2.0)
        z = [complex(v) for v in ((x - comp.center) + 1j * comp.gamma) / s2]
        value, jac = _exact(x, z, complex(0.0, comp.gamma / s2), comp.amplitude, comp.sigma)
        got_value, got_jac = _kernel(x, params)
        assert _value_excess(got_value, value, comp.amplitude) <= 0.0
        assert _column_excess(got_jac, jac) <= 0.0
        assert _value_excess(got_value * (1 + 1e-11), value, comp.amplitude) > 0.0
        assert _column_excess(got_jac * (1 + 1e-8), jac) > 0.0


def _difference_error(x: Array, params: dict[str, float], jac: Array) -> float:
    """Largest $|J - D| / \\max|J_\\mathrm{col}|$ with central differences $D$."""
    width = abs(params["sigma"]) + abs(params["gamma"])
    worst = 0.0
    for col, name in enumerate(_NAMES):
        length = abs(params["amplitude"]) if name == "amplitude" else width
        h = float(np.cbrt(np.finfo(float).eps)) * length
        up, down = dict(params), dict(params)
        up[name] += h
        down[name] -= h
        diff = (_kernel(x, up)[0] - _kernel(x, down)[0]) / (up[name] - down[name])
        worst = max(worst, float(np.max(np.abs(jac[:, col] - diff)) / np.abs(jac[:, col]).max()))
    return worst


@pytest.mark.parametrize(
    "values",
    [(4.0, 0.5, 1.0, 0.7), (1e-3, 0.0, 0.05, 0.05), (5.0, -2.0, 3.0, -1.2), (1.5, 0.3, 0.2, 4.0)],
    ids=["nominal", "narrow", "negative-gamma", "lorentzian-dominated"],
)
def test_jacobian_matches_central_differences_over_eight_sigma(
    values: tuple[float, float, float, float],
) -> None:
    params = dict(zip(_NAMES, values, strict=True))
    steps = np.array([-8.0, -4.0, -2.0, -1.0, -0.1, 0.0, 0.1, 1.0, 2.0, 4.0, 8.0])
    x = params["center"] + steps * params["sigma"]
    _, jac = _kernel(x, params)
    assert _difference_error(x, params, jac) <= 1e-7
    assert _difference_error(x, params, jac * (1 + 1e-6)) > 1e-7


def _clause_grid() -> dict[float, list[float]]:
    """The complete lines of the table: 40 logarithmic ``y``, each with 50 even ``x``."""
    even = [100.0 * k / 49 for k in range(50)]
    lines: dict[float, list[float]] = {}
    for z in _reference():
        if z.imag > 0 and min(abs(z.real - x) for x in even) < 1e-9:
            lines.setdefault(z.imag, []).append(z.real)
    log = [-6.0 + 9.0 * k / 39 for k in range(40)]
    return {
        y: sorted(xs)
        for y, xs in lines.items()
        if len(xs) >= 50 and min(abs(np.log10(y) - v) for v in log) < 1e-9
    }


def test_the_faddeeva_function_over_the_whole_grid() -> None:
    r"""$w(x + iy)$ for $y$ in $[10^{-6}, 10^3]$ and $x$ in $[0, 100]$, seen through the kernel.

    With $\sigma = 1/\sqrt2$, $c = 0$, $\gamma = y$ and $A = \mathrm{Re}\,w(iy)$ the kernel is
    $\mathrm{Re}\,w(x + iy)$. It is checked to $10^{-12}|w| + 10^{-16}\,\mathrm{erfcx}(y)$.
    The kernel does not give the imaginary part itself. It enters the
    derivative over the position, $\partial f/\partial c = 2(x\,\mathrm{Re}\,w - y\,\mathrm{Im}\,w)$,
    where the two terms cancel for large $|z|$, so that this is checked against
    $w'$ of the table and to the size of the terms.
    """
    table = _reference()
    assert len(table) >= 2000
    grid = _clause_grid()
    assert len(grid) == 40
    sigma = float(np.sqrt(0.5))
    for y, xs in grid.items():
        exact = np.array([table[complex(x, y)][0] for x in xs])
        slope = np.array([table[complex(x, y)][1] for x in xs])
        axis = table[complex(0.0, y)][0].real
        params = json.dumps({"amplitude": axis, "center": 0.0, "sigma": sigma, "gamma": y})
        _, jacobian = _core.kernel_jacobian("true_voigt", params, np.array(xs))
        value = axis * jacobian[:, 0]
        bound = 1e-12 * np.abs(exact) + 1e-16 * axis
        assert np.all(np.abs(value - exact.real) <= bound), y
        # The width 1/sqrt(2) is itself rounded, which moves z by 1e-16 of itself.
        size = np.abs(np.array(xs) + 1j * y) * np.abs(exact)
        assert np.all(np.abs(-jacobian[:, 1] - slope.real) <= 1e-11 * size + 1e-15 * axis), y
