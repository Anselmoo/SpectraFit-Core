r"""Covariance of a Lorentzian doublet against a 50-digit inverse.

Two Lorentzians $A/(1 + ((x - c)/s)^2)$ separated by $\delta$ widths (FWHM
$= 2s$), with $\sigma = 10^{-3}$ on every point. At the true parameters the
covariance is $(J_w^\mathsf{T} J_w)^{-1}$, evaluated here in 50-digit decimal
arithmetic. Every element, relative to $\sqrt{C_{ii} C_{jj}}$, is within
$\max(10\,\kappa(J_w)\,\epsilon, 10^{-12})$, and ``condition_number`` is within
$10^{-3}$ of $\kappa(J)^2$. $\kappa(J)$ reaches about $1.4 \times 10^5$, where
the normal equations in double precision lose more than the bound allows.
"""

from __future__ import annotations

import json
from decimal import Decimal, localcontext

import numpy as np
import numpy.typing as npt
import pytest
from spectrafit_core import FitResult, _core

Array = npt.NDArray[np.float64]

_EPS = float(np.finfo(float).eps)
_SIGMA = 1e-3


def _inverse(m: list[list[Decimal]]) -> list[list[Decimal]]:
    """Gauss-Jordan inverse with partial pivoting."""
    n = len(m)
    a = [row[:] + [Decimal(int(i == j)) for j in range(n)] for i, row in enumerate(m)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        a[col], a[pivot] = a[pivot], a[col]
        d = a[col][col]
        a[col] = [v / d for v in a[col]]
        for r in range(n):
            if r != col:
                f = a[r][col]
                a[r] = [v - f * w for v, w in zip(a[r], a[col], strict=True)]
    return [row[n:] for row in a]


def _jacobian(x: Array, peaks: list[tuple[float, float, float]]) -> list[list[Decimal]]:
    rows = []
    for xf in x:
        row: list[Decimal] = []
        for a, c, s in (tuple(map(Decimal, peak)) for peak in peaks):
            u = (Decimal(float(xf)) - c) / s
            d = 1 + u * u
            dc = 2 * a * u / (s * d * d)
            row += [1 / d, dc, dc * u]
        rows.append(row)
    return rows


def _worst(got: Array, want: Array) -> float:
    scale = np.sqrt(np.outer(np.diag(want), np.diag(want)))
    return float(np.max(np.abs(got - want) / scale))


@pytest.mark.parametrize("delta", [1.0, 0.3, 0.1, 0.03])
def test_doublet_covariance_and_condition_number(delta: float) -> None:
    x = np.linspace(-6.0, 6.0, 401)
    peaks = [(1.0, -delta, 1.0), (0.8, delta, 1.0)]
    graph = json.dumps(
        {
            "schema_version": "0.1",
            "expr_edges": [],
            "nodes": [
                {
                    "id": node_id,
                    "model_type": "lorentzian",
                    "parameters": {
                        k: {"value": v, "vary": True, "min": None, "max": None}
                        for k, v in zip(("amplitude", "center", "sigma"), peak, strict=True)
                    },
                }
                for node_id, peak in zip("ab", peaks, strict=True)
            ],
        },
    )
    y = np.sum([a / (1.0 + ((x - c) / s) ** 2) for a, c, s in peaks], axis=0)
    options = json.dumps({"solver": "lm", "max_iterations": 1, "tolerance": 1e-10})
    result = FitResult.model_validate_json(
        _core.fit_arrays(graph, x, y, np.full(x.size, _SIGMA), [x.size], 1, options),
    )
    assert result.covariance is not None
    assert result.covariance_param_order == [
        f"{n}.{k}" for n in "ab" for k in ("amplitude", "center", "sigma")
    ]

    with localcontext() as context:
        context.prec = 50
        jac = _jacobian(x, peaks)
        gram = [[sum((r[i] * r[j] for r in jac), Decimal(0)) for j in range(6)] for i in range(6)]
        exact = np.array(
            [[float(v * Decimal(_SIGMA) ** 2) for v in row] for row in _inverse(gram)],
        )
    j64 = np.array(jac, dtype=float)
    singular = np.linalg.svd(j64, compute_uv=False)
    kappa = float(singular[0] / singular[-1])
    tolerance = max(10.0 * kappa * _EPS, 1e-12)

    assert _worst(np.array(result.covariance, dtype=float), exact) <= tolerance
    assert result.condition_number == pytest.approx(kappa**2, rel=1e-3)
    if delta < 0.05:
        jw = j64 / _SIGMA
        normal_equations = np.linalg.inv(jw.T @ jw)
        assert _worst(normal_equations, exact) > tolerance
