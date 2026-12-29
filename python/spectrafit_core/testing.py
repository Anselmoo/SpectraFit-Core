r"""Test kit for kernel Jacobians: ``check_jvp``.

[`check_jvp`][spectrafit_core.testing.check_jvp] compares the declared
Jacobian of a built-in kernel, the one the solvers use, with a finite-difference
reference along random directions. Every kernel states one length $L_i$ per parameter
over which its curve changes: the width for a position or a width, the parameter's own
size for a height or an exponent. A random unit direction $u$ moves parameter $i$ along
$v_i = L_i u_i$. The reference for $J(x, p)\,v$ is the Richardson-extrapolated central
difference

$$
D(h) = \frac{f(x, p + h v) - f(x, p - h v)}{2h}, \qquad
R = \frac{4\,D(h/2) - D(h)}{3},
$$

with $h = \epsilon^{1/3}$, at any position and any width. An entry fails when
$|a - R| > \max(\mathrm{rtol}\,|R|, \mathrm{atol})$, where $a$ is the declared
$J v$. The directions come from a seeded SplitMix64 generator, so a report is
reproducible on every platform. The check runs in the compiled engine
(``spectrafit_models::testing::check_jvp``) with the GIL released.

The module is part of every wheel and is not re-exported from
``spectrafit_core``; import it as ``from spectrafit_core.testing import
check_jvp``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from importlib import import_module

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from .models import ModelType

__all__ = ["JvpFailure", "JvpReport", "check_jvp"]


class JvpFailure(BaseModel):
    r"""One entry of $J v$ that missed the tolerance.

    Attributes:
        point (int): Index of the point in ``x``.
        direction (int): Index of the direction (0-based, in generation order).
        analytic (float): The declared Jacobian times the direction.
        reference (float): The Richardson-extrapolated finite-difference
            reference $R$.
        rel_err (float): $|a - R| / \max(|R|, \mathrm{atol}/\mathrm{rtol})$.
        reference_err (float): Estimated error of the reference itself,
            $|R - D(h/2)|$; far below $|a - R|$ means a kernel error, not a
            noisy reference.

    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    point: int
    direction: int
    analytic: float
    reference: float
    rel_err: float
    reference_err: float


class JvpReport(BaseModel):
    r"""Outcome of [`check_jvp`][spectrafit_core.testing.check_jvp].

    Attributes:
        kind (ModelType): The kernel checked.
        param_names (tuple[str, ...]): The kernel's parameter names, in the
            order of its Jacobian columns.
        worst_rel_err (float): Largest relative error over every point and
            direction, passing or not; $\infty$ if any value was not finite.
        atol (float): The absolute tolerance used.
        feature_scales (tuple[float, ...]): The length $L_i$ of each parameter, in the
            order of ``param_names``.
        n_checked (int): Number of comparisons (points times directions).
        passed (bool): ``True`` when no entry missed the tolerance.
        failures (tuple[JvpFailure, ...]): Every entry that missed the
            tolerance, point-major.
        core_sha (str): Git commit of the engine binary, ``"unknown"`` when
            the build did not record it.

    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: ModelType
    param_names: tuple[str, ...]
    worst_rel_err: float
    atol: float
    feature_scales: tuple[float, ...]
    n_checked: int
    passed: bool
    failures: tuple[JvpFailure, ...]
    core_sha: str


def _points(
    x: Sequence[float] | Sequence[Sequence[float]] | NDArray[np.float64],
) -> list[list[float]]:
    """One coordinate list per point: 1-D ``x`` is one coordinate per point."""
    arr = np.asarray(x, dtype=np.float64)
    match arr.ndim:
        case 1:
            arr = arr[:, np.newaxis]
        case 2:
            pass
        case _:
            msg = f"x must be 1-D (one coordinate per point) or 2-D (points by coordinates), got {arr.ndim}-D"
            raise ValueError(msg)
    bad = np.argwhere(~np.isfinite(arr))
    if bad.size:
        i, j = (int(v) for v in bad[0])
        msg = f"point {i} coordinate {j} is not finite"
        raise ValueError(msg)
    return arr.tolist()


def check_jvp(
    model_type: ModelType | str,
    params: Mapping[str, float],
    x: Sequence[float] | Sequence[Sequence[float]] | NDArray[np.float64],
    *,
    n_directions: int = 10,
    seed: int = 0,
    rtol: float = 1e-6,
    atol: float | None = None,
) -> JvpReport:
    r"""Check the declared Jacobian of a built-in kernel along random directions.

    Args:
        model_type (ModelType | str): The kernel, as a
            [`ModelType`][spectrafit_core.ModelType] or its wire string.
        params (Mapping[str, float]): Parameter values keyed by the kernel's
            parameter names (``{"amplitude": 1.0, "center": 0.3, "sigma":
            0.8}`` for ``gaussian``); exactly the kernel's names.
        x (Sequence[float] | Sequence[Sequence[float]] | NDArray[np.float64]):
            The points. 1-D: one coordinate per point. 2-D: one row of
            coordinates per point (``gaussian2d``, ``gaussian_nd``; for
            ``gaussian_nd`` the row length sets the dimension).
        n_directions (int): Random directions per point, 1 to 10 000.
        seed (int): Seed of the direction generator, $0 \le$ ``seed``
            $< 2^{64}$.
        rtol (float): Relative tolerance on $J v$ (positive).
        atol (float | None): Absolute tolerance on $J v$ (positive);
            ``None`` uses $10^{-10}$ times the largest $|f|$ over the points,
            about three times the rounding of the reference.

    Returns:
        The report; ``report.passed`` is the verdict.

    Raises:
        ValueError: An unknown ``model_type``, a non-finite parameter or
            coordinate, ``x`` of more than two dimensions or a ``seed``
            outside $[0, 2^{64})$.
        SpecError: Raised by the engine (a ``ValueError`` subclass) for ``kinetic_ode``, whose curve has the
            tolerance of a solver, for
            parameter names that are not exactly the kernel's, no points, a
            point of the wrong size, ``n_directions`` outside 1 to 10 000, or a
            non-positive ``rtol`` or ``atol``.

    """
    kind = ModelType(model_type)
    for name, value in params.items():
        if not math.isfinite(value):
            msg = f"parameter '{name}' is not finite"
            raise ValueError(msg)
    if not 0 <= seed < 2**64:
        msg = f"seed must be in [0, 2**64), got {seed}"
        raise ValueError(msg)
    options = {"n_directions": n_directions, "seed": seed, "rtol": rtol, "atol": atol}
    core = import_module("spectrafit_core._core")
    raw = core.check_jvp(
        kind.value,
        json.dumps({name: float(value) for name, value in params.items()}),
        json.dumps(_points(x)),
        json.dumps(options),
    )
    return JvpReport.model_validate_json(raw)
