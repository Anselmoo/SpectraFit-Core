r"""``_core.kernel_jacobian`` against closed forms where a value-scaled step fails.

At position 7100 with widths 1 and 0.01, at position 0 with width $10^{-4}$ and
at a centre of exactly 0, each derivative equals the formula written out here to
$10^{-6}$ of its column maximum. With $z = (x - c)/\sigma$:

- Gaussian $A e^{-z^2/2}$ and Lorentzian $A/(1 + z^2)$,
- Moffat $A (1 + z^2)^{-\beta}$,
- Student-t $A (1 + z^2/\nu)^{-(\nu + 1)/2}$,
- Pearson VII $A (1 + z^2 (2^{1/m} - 1))^{-m}$.
"""

from __future__ import annotations

import json
from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import pytest
from spectrafit_core import _core

Array = npt.NDArray[np.float64]


def _columns(x: Array, c: float, s: float, f: Array, df_dz: Array, unit: Array) -> list[Array]:
    """Amplitude, centre and width columns of a peak $f(z) = A\\,u(z)$."""
    z = (x - c) / s
    return [unit, -df_dz / s, -df_dz * z / s]


def _gaussian(x: Array, a: float, c: float, s: float) -> list[Array]:
    z = (x - c) / s
    u = np.exp(-0.5 * z * z)
    return _columns(x, c, s, a * u, -z * a * u, u)


def _lorentzian(x: Array, a: float, c: float, s: float) -> list[Array]:
    z = (x - c) / s
    u = 1.0 / (1.0 + z * z)
    return _columns(x, c, s, a * u, -2.0 * z * a * u * u, u)


def _moffat(x: Array, a: float, c: float, s: float, beta: float) -> list[Array]:
    z = (x - c) / s
    base = 1.0 + z * z
    u = base**-beta
    f = a * u
    return [*_columns(x, c, s, f, -2.0 * beta * z * f / base, u), -f * np.log(base)]


def _students_t(x: Array, a: float, c: float, s: float, nu: float) -> list[Array]:
    z = (x - c) / s
    base = 1.0 + z * z / nu
    k = (nu + 1.0) / 2.0
    u = base**-k
    f = a * u
    d_nu = f * (k * z * z / (nu * nu * base) - 0.5 * np.log(base))
    return [*_columns(x, c, s, f, -2.0 * k * z * f / (nu * base), u), d_nu]


def _pearson7(x: Array, a: float, c: float, s: float, m: float) -> list[Array]:
    z = (x - c) / s
    k = 2.0 ** (1.0 / m) - 1.0
    base = 1.0 + z * z * k
    u = base**-m
    f = a * u
    d_m = f * (-np.log(base) + z * z * 2.0 ** (1.0 / m) * np.log(2.0) / (m * base))
    return [*_columns(x, c, s, f, -2.0 * m * k * z * f / base, u), d_m]


_KINDS: dict[str, tuple[Callable[..., list[Array]], dict[str, float]]] = {
    "gaussian": (_gaussian, {}),
    "lorentzian": (_lorentzian, {}),
    "moffat": (_moffat, {"beta": 1.5}),
    "students_t": (_students_t, {"nu": 3.0}),
    "pearson7": (_pearson7, {"m": 1.8}),
}


def _excess(got: Array, want: Array) -> float:
    return float(np.max(np.abs(got - want) - 1e-6 * np.abs(want).max(axis=0)))


def _check(kind: str, center: float, width: float, x: Array) -> None:
    formula, shape = _KINDS[kind]
    params = {"amplitude": 2.5, "center": center, "sigma": width, **shape}
    _, jac = _core.kernel_jacobian(kind, json.dumps(params), x)
    want = np.column_stack(formula(x, *params.values()))
    assert _excess(np.asarray(jac), want) <= 0.0
    planted = np.asarray(jac).copy()
    planted[:, 1] *= 1.001
    assert _excess(planted, want) > 0.0


@pytest.mark.parametrize(("center", "width"), [(7100.0, 1.0), (7100.0, 0.01), (0.0, 1e-4)])
@pytest.mark.parametrize("kind", sorted(_KINDS))
def test_derivatives_equal_the_formulas_at_any_position(
    kind: str,
    center: float,
    width: float,
) -> None:
    _check(kind, center, width, center + width * np.linspace(-4.0, 4.0, 41))


@pytest.mark.parametrize("kind", ["moffat", "students_t"])
def test_center_column_at_center_zero(kind: str) -> None:
    _check(kind, 0.0, 0.8, np.array([-1.0, 0.0, 1.0]))
