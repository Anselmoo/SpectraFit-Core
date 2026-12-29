r"""Eigen-decomposition of a Hermitian matrix, with derivatives for a fit.

Where levels of $H$ meet, one eigenvalue has no derivative: $\mathrm{diag}(p, -p)$ has the sorted
eigenvalues $\mp|p|$, with a kink at $p = 0$, and the eigenvectors of a degenerate level are
an arbitrary basis of its space. Two kinds of quantities stay smooth, and only these have
derivatives here:

- the **sum** over a cluster of close levels
  ([`EighResult.cluster_sum_derivatives`][spectrafit_core.eigen.EighResult]), as long as the
  cluster stays apart from the other levels;
- a **spectrum** ([`line_spectrum`][spectrafit_core.eigen.line_spectrum])
  $S(x) = \sum_k \langle u_k|W|u_k\rangle\, f(x - \lambda_k)$, the sum over all
  levels.

An isolated level is a cluster of its own, so its derivative is there too. Neighbouring
levels belong to one cluster when they are at most
[`EighOptions.cluster_tau_rel`][spectrafit_core.eigen.EighOptions] $\cdot \|H\|_F$ apart.

The module is part of every wheel and is not re-exported from ``spectrafit_core``;
import it as ``from spectrafit_core.eigen import eigh``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from importlib import import_module
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel, ConfigDict, Field

__all__ = ["EighOptions", "EighResult", "LineSpectrum", "eigh", "line_spectrum"]


class EighOptions(BaseModel):
    r"""Settings of the eigen-decomposition.

    Attributes:
        cluster_tau_rel (float): Largest distance of neighbouring levels of one cluster,
            relative to the Frobenius norm of the matrix. It has to lie well below the
            width of a line and well above rounding: two levels just outside of a cluster lose
            digits like $\epsilon / \tau$, and a cluster as wide as $\tau \|H\|_F$ is off by
            about $(\tau \|H\|_F / w)^2$ of the derivative for lines of width $w$. 0 turns clustering
            off; derivatives are then wrong at a degeneracy.

    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    cluster_tau_rel: float = Field(default=1e-8, ge=0.0, allow_inf_nan=False)


class EighResult(BaseModel):
    r"""The decomposition $H = U \Lambda U^\dagger$ and the derivatives of its level sums.

    Attributes:
        values (NDArray[np.float64]): The eigenvalues, ascending. There is no derivative
            of a single one; see the module.
        vectors (NDArray[np.complex128]): The eigenvectors as columns. Those of a cluster are one
            basis among many, and the phase of each is arbitrary.
        clusters (tuple[tuple[int, int], ...]): The positions ``start`` to ``stop`` (not
            included) of each cluster of close levels.
        cluster_sums (NDArray[np.float64]): The sum of the eigenvalues of each cluster.
        cluster_sum_derivatives (NDArray[np.float64]): Derivative of each sum along each
            direction, of shape ``(directions, clusters)``.
        cluster_tau_rel (float): The bound for a cluster that was used.

    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    values: NDArray[np.float64]
    vectors: NDArray[np.complex128]
    clusters: tuple[tuple[int, int], ...]
    cluster_sums: NDArray[np.float64]
    cluster_sum_derivatives: NDArray[np.float64]
    cluster_tau_rel: float


class LineSpectrum(BaseModel):
    r"""A spectrum over the levels of a matrix, and its derivatives.

    Attributes:
        values (NDArray[np.float64]): $S(x)$ at each ``x``.
        derivatives (NDArray[np.float64]): Derivative of $S(x)$ along each direction, of shape
            ``(directions, len(x))``.
        clusters (tuple[tuple[int, int], ...]): The clusters of close levels, as in
            [`EighResult`][spectrafit_core.eigen.EighResult].
        cluster_tau_rel (float): The bound for a cluster that was used.

    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    values: NDArray[np.float64]
    derivatives: NDArray[np.float64]
    clusters: tuple[tuple[int, int], ...]
    cluster_tau_rel: float


def _rows(matrix: ArrayLike) -> dict[str, list[list[float]]]:
    """The real and imaginary parts of a matrix as rows."""
    m = np.asarray(matrix, dtype=np.complex128)
    if m.ndim != 2:
        msg = f"expected a matrix, got an array with {m.ndim} dimensions"
        raise ValueError(msg)
    if not np.isfinite(m).all():
        msg = "every entry of a matrix must be finite"
        raise ValueError(msg)
    return {"re": m.real.tolist(), "im": m.imag.tolist()}


def _solve(
    matrix: ArrayLike,
    directions: Sequence[ArrayLike],
    options: EighOptions | None,
    spectrum: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The engine's answer for ``matrix``."""
    request: dict[str, Any] = {
        "matrix": _rows(matrix),
        "directions": [_rows(d) for d in directions],
        "cluster_tau_rel": (options or EighOptions()).cluster_tau_rel,
    }
    if spectrum is not None:
        request["spectrum"] = spectrum
    core = import_module("spectrafit_core._core")
    return json.loads(core.eigh(json.dumps(request)))


def eigh(
    matrix: ArrayLike,
    directions: Sequence[ArrayLike] = (),
    *,
    options: EighOptions | None = None,
) -> EighResult:
    r"""Decompose a Hermitian matrix and differentiate the sums over its clusters of levels.

    The derivative of the sum over a cluster along $dH$ is
    $\sum_{k \in c} \langle u_k|dH|u_k\rangle$. The result does not depend on the
    number of threads.

    Args:
        matrix (ArrayLike): The Hermitian matrix, real or complex.
        directions (Sequence[ArrayLike]): Hermitian matrices along which it changes, for example
            $\partial H/\partial p$ for each parameter $p$.
        options (EighOptions | None): The bound for a cluster; ``None`` for the default.

    Returns:
        The levels, the clusters, and the derivative of each cluster's sum.

    Raises:
        ValueError: An array that is not a matrix, or an entry that is not finite.
        SpecError: A matrix that is not square, not Hermitian or not of the size of the others
            (a ``ValueError`` subclass).

    """
    raw = _solve(matrix, directions, options)
    sums = np.array(raw["cluster_sum_derivatives"], dtype=np.float64)
    return EighResult(
        values=np.array(raw["values"]),
        vectors=np.array(raw["vectors"]["re"]) + 1j * np.array(raw["vectors"]["im"]),
        clusters=tuple((start, stop) for start, stop in raw["clusters"]),
        cluster_sums=np.array(raw["cluster_sums"]),
        cluster_sum_derivatives=sums.reshape(len(directions), len(raw["clusters"])),
        cluster_tau_rel=raw["cluster_tau_rel"],
    )


def line_spectrum(
    matrix: ArrayLike,
    observable: ArrayLike,
    x: ArrayLike,
    *,
    width: float,
    shape: Literal["lorentzian", "gaussian"] = "lorentzian",
    directions: Sequence[ArrayLike] = (),
    options: EighOptions | None = None,
) -> LineSpectrum:
    r"""The spectrum $S(x) = \sum_k \langle u_k|W|u_k\rangle\, f(x - \lambda_k)$ of a matrix.

    Here $f(z)$ is the line shape, and $g_x(t) = f(x - t)$ is its value at the point $x$ for a
    level at $t$. With $D = U^\dagger dH\,U$ and $V = U^\dagger W U$ the derivative along $dH$ is
    $\sum_{ij} V_{ji} D_{ij}\, g_x[\lambda_i, \lambda_j]$, where $g_x[a, b]$ is the divided
    difference $(g_x(a) - g_x(b))/(a - b)$. For two levels of one cluster with the middle $m$ it is
    the derivative $g_x'(m) = -f'(x - m)$.

    $S$ is linear in $W$, so its derivative for a change $dW$ is the spectrum of $dW$.

    Args:
        matrix (ArrayLike): The Hermitian matrix $H$. Its eigenvalues are the positions of the lines.
        observable (ArrayLike): The Hermitian matrix $W$, for example $|t\rangle\langle t|$ for a
            transition to the state $t$, or a sum of such terms.
        x (ArrayLike): The points, one-dimensional.
        width (float): Half width at half maximum of a Lorentzian, standard deviation of a Gaussian.
        shape (Literal["lorentzian", "gaussian"]): The line shape, of height 1.
        directions (Sequence[ArrayLike]): Hermitian matrices along which $H$ changes.
        options (EighOptions | None): The bound for a cluster; ``None`` for the default.

    Returns:
        The spectrum and its derivative along each direction.

    Raises:
        ValueError: An array of the wrong number of dimensions, or an entry that is not finite.
        SpecError: A matrix that is not square, not Hermitian or not of the size of the
            others, or a ``width`` that is not positive (a ``ValueError`` subclass).

    """
    points = np.asarray(x, dtype=np.float64)
    if points.ndim != 1 or not np.isfinite(points).all():
        msg = "x must be one-dimensional and finite"
        raise ValueError(msg)
    spectrum = {
        "observable": _rows(observable),
        "x": points.tolist(),
        "shape": shape,
        "width": float(width),
    }
    raw = _solve(matrix, directions, options, spectrum)
    derivatives = np.array(raw["spectrum"]["derivatives"], dtype=np.float64)
    return LineSpectrum(
        values=np.array(raw["spectrum"]["values"], dtype=np.float64),
        derivatives=derivatives.reshape(len(directions), len(points)),
        clusters=tuple((start, stop) for start, stop in raw["clusters"]),
        cluster_tau_rel=raw["cluster_tau_rel"],
    )
