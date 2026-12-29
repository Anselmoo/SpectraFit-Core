"""Standard errors against an exact oracle, through the Python boundary.

The covariance is computed from a thin SVD of the column-equilibrated
weighted Jacobian, never from the normal equations J^T J, whose inverse
loses about twice as many digits. The oracle here is the exact covariance
(J_w^T J_w)^-1 (times RSS/dof without sigma) at the reported parameters:
the analytic Jacobian of the Gaussian and linear kernels and the inverse are
evaluated in 50-digit decimal arithmetic (stdlib ``decimal``), so solver
convergence does not enter.

- A well-conditioned XAS-like fit (equilibrated condition number about 3e5)
  is exact to 1e-12 on lm, trf and varpro, with and without sigma.
- A doublet whose centres are 1, 0.3, 0.1 and 0.03 widths apart (condition
  number of the equilibrated Jacobian about 9e2, 4e5, 9e7 and 4e10) is exact
  to 10 times that condition number times machine epsilon, and nothing is
  named: the SVD resolves the pair.
- At 0.01 and 0.003 widths (condition number about 9e12 and beyond) the
  smallest singular value is below 2**10 * p * eps times the largest, a null
  direction at working precision: no standard error, and
  ``parameter_unidentified``.
"""

from __future__ import annotations

import json
from decimal import Decimal, getcontext

import numpy as np
import pytest
from spectrafit_core import FitResult, _core

EPS = float(np.finfo(float).eps)
getcontext().prec = 50


def _par(v: float) -> dict[str, float | bool | None]:
    return {"value": v, "vary": True, "min": None, "max": None}


def _gauss(i: str, a: float, c: float, s: float) -> dict[str, object]:
    p = {"amplitude": _par(a), "center": _par(c), "sigma": _par(s)}
    return {"id": i, "model_type": "gaussian", "parameters": p}


def _graph(nodes: list[dict[str, object]]) -> str:
    return json.dumps({"schema_version": "0.1", "expr_edges": [], "nodes": nodes})


def _fit(
    graph: str,
    x: np.ndarray,
    y: np.ndarray,
    sigma: np.ndarray | None,
    solver: str,
) -> FitResult:
    options = json.dumps({"solver": solver, "max_iterations": 200, "tolerance": 1e-10})
    return FitResult.model_validate_json(_core.fit_arrays(graph, x, y, sigma, [x.size], 1, options))


def _clean(graph: str, x: np.ndarray) -> np.ndarray:
    flat = {
        f"{n['id']}.{k}": p["value"]
        for n in json.loads(graph)["nodes"]
        for k, p in n["parameters"].items()
    }
    data = json.dumps({"x": [[float(v)] for v in x], "y": [0.0] * x.size})
    return np.array(json.loads(_core.evaluate(graph, json.dumps(flat), data)))


def _inverse(m: list[list[Decimal]]) -> list[list[Decimal]]:
    """Gauss-Jordan inverse with partial pivoting, in the decimal context."""
    n = len(m)
    a = [row[:] + [Decimal(int(i == j)) for j in range(n)] for i, row in enumerate(m)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(a[r][col]))
        a[col], a[piv] = a[piv], a[col]
        d = a[col][col]
        a[col] = [v / d for v in a[col]]
        for r in range(n):
            if r != col and a[r][col] != 0:
                f = a[r][col]
                a[r] = [v - f * w for v, w in zip(a[r], a[col], strict=True)]
    return [row[n:] for row in a]


def _exact_stderr(result: FitResult, x: np.ndarray, sigma: np.ndarray | None) -> dict[str, float]:
    """Exact standard errors at the reported parameters (Gaussian and linear nodes)."""
    order = list(result.covariance_param_order)
    value = {k: Decimal(result.parameters[k].value) for k in order}
    nodes = sorted({k.split(".")[0] for k in order})
    rows: list[list[Decimal]] = []
    for i, xf in enumerate(x):
        xv = Decimal(float(xf))
        w = Decimal(1) if sigma is None else 1 / Decimal(float(sigma[i]))
        row = [Decimal(0)] * len(order)
        for n in nodes:
            if f"{n}.slope" in value:
                row[order.index(f"{n}.slope")] = xv * w
                row[order.index(f"{n}.intercept")] = w
                continue
            a, c, s = (value[f"{n}.{k}"] for k in ("amplitude", "center", "sigma"))
            e = (-((xv - c) ** 2) / (2 * s * s)).exp()
            row[order.index(f"{n}.amplitude")] = e * w
            row[order.index(f"{n}.center")] = a * e * (xv - c) / s**2 * w
            row[order.index(f"{n}.sigma")] = a * e * (xv - c) ** 2 / s**3 * w
        rows.append(row)
    p = len(order)
    gram = [[sum(r[i] * r[j] for r in rows) for j in range(p)] for i in range(p)]
    cov = _inverse(gram)
    scale = Decimal(1)
    if sigma is None:
        scale = sum(Decimal(v) ** 2 for v in result.residuals) / result.dof
    return {k: float((cov[i][i] * scale).sqrt()) for i, k in enumerate(order)}


def _kappa_eq(result: FitResult, x: np.ndarray) -> float:
    """Condition number of the column-equilibrated Jacobian (float64, for the tolerance only)."""
    order = list(result.covariance_param_order)
    v = {k: result.parameters[k].value for k in order}
    cols = []
    for k in order:
        n, name = k.split(".")
        a, c, s = v[f"{n}.amplitude"], v[f"{n}.center"], v[f"{n}.sigma"]
        e = np.exp(-((x - c) ** 2) / (2 * s * s))
        cols.append(
            {
                "amplitude": e,
                "center": a * e * (x - c) / s**2,
                "sigma": a * e * (x - c) ** 2 / s**3,
            }[name],
        )
    j = np.array(cols).T
    sv = np.linalg.svd(j / np.linalg.norm(j, axis=0), compute_uv=False)
    return float(sv[0] / sv[-1])


def _noise(n: int) -> np.ndarray:
    return np.random.default_rng(101).standard_normal(n)


@pytest.mark.parametrize("sigma", [True, False])
@pytest.mark.parametrize("solver", ["lm", "trf", "varpro"])
def test_well_conditioned_xas_fit_is_exact_to_1e_12(solver: str, sigma: bool) -> None:
    x = np.linspace(7080.0, 7180.0, 501)
    line = {
        "id": "bg",
        "model_type": "linear",
        "parameters": {"slope": _par(0.001), "intercept": _par(-6.9)},
    }
    truth = _graph([_gauss("g1", 1.0, 7112.0, 0.6), _gauss("g2", 0.5, 7114.5, 0.8), line])
    y = _clean(truth, x) + 0.02 * _noise(x.size)
    s = np.full(x.size, 0.02) if sigma else None
    line_start = {
        "id": "bg",
        "model_type": "linear",
        "parameters": {"slope": _par(0.00103), "intercept": _par(-7.1)},
    }
    start = _graph(
        [_gauss("g1", 1.03, 7112.3, 0.618), _gauss("g2", 0.515, 7114.8, 0.824), line_start],
    )
    result = _fit(start, x, y, s, solver)
    assert result.success, result.message
    exact = _exact_stderr(result, x, s)
    for k, want in exact.items():
        got = result.parameters[k].stderr
        assert got is not None, k
        assert got == pytest.approx(want, rel=1e-12), k


@pytest.mark.parametrize("delta", [1.0, 0.3, 0.1, 0.03])
def test_doublet_stderr_is_exact_to_kappa_epsilon(delta: float) -> None:
    x = np.linspace(-6.0, 6.0, 401)
    nodes = [_gauss("a", 1.0, -delta / 2, 1.0), _gauss("b", 0.8, delta / 2, 1.0)]
    y = _clean(_graph(nodes), x)
    s = np.full(x.size, 1e-3)
    options = json.dumps({"solver": "lm", "max_iterations": 1, "tolerance": 1e-10})
    result = FitResult.model_validate_json(
        _core.fit_arrays(_graph(nodes), x, y, s, [x.size], 1, options),
    )
    exact = _exact_stderr(result, x, s)
    tol = max(10.0 * _kappa_eq(result, x) * EPS, 1e-12)
    for k, want in exact.items():
        got = result.parameters[k].stderr
        assert got is not None, k
        assert got == pytest.approx(want, rel=tol), (k, tol)
    assert [w for w in result.warnings if w.kind == "parameter_unidentified"] == []


@pytest.mark.parametrize("delta", [0.01, 0.003])
def test_unresolved_doublet_has_no_stderr_and_is_unidentified(delta: float) -> None:
    x = np.linspace(-6.0, 6.0, 401)
    nodes = [_gauss("a", 1.0, -delta / 2, 1.0), _gauss("b", 0.8, delta / 2, 1.0)]
    y = _clean(_graph(nodes), x)
    s = np.full(x.size, 1e-3)
    options = json.dumps({"solver": "lm", "max_iterations": 1, "tolerance": 1e-10})
    result = FitResult.model_validate_json(
        _core.fit_arrays(_graph(nodes), x, y, s, [x.size], 1, options),
    )
    assert result.covariance is None
    assert all(p.stderr is None for p in result.parameters.values())
    kinds = [w.kind for w in result.warnings]
    assert kinds.count("parameter_unidentified") == 1, result.warnings
    assert "covariance_ill_conditioned" not in kinds, result.warnings
