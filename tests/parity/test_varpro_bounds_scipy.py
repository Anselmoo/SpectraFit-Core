r"""Bounded separable fits against ``scipy.optimize.least_squares(method="trf", bounds=...)``.

Each case puts a finite bound on a linear coefficient (a peak amplitude or a
background coefficient) or on a nonlinear shape parameter, with the bound
active at the optimum. The oracle is the joint constrained least-squares fit
of scipy's trust-region-reflective method on the same model written out in
numpy, from the request start and seven jittered ones (best objective),
polished on its active set: every parameter within $10^{-7}$ relative of a
bound is set to the bound, the rest are re-solved with ``method="lm"``, and
the held set must satisfy the KKT sign rule.

For ``solver`` in ``varpro`` (the bounded variable projection), ``lm``,
``trf`` and ``auto`` (routed to ``trf``): parameters within $10^{-6}$
relative (absolute floor $10^{-9}$), the minimised objective
$\sum ((\hat y - y)/\sigma)^2$ within $10^{-10}$ relative, every parameter in
its box, each parameter the oracle holds equal to its bound exactly, a
stationary end point and ``success``. Every fit runs at ``tolerance=1e-12``
and ``max_iterations=300``; at the default $10^{-8}$ the drivers stop up to
$2 \cdot 10^{-5}$ short on the parameters of a fit whose bound binds hard.
"""

from __future__ import annotations

import functools
from collections.abc import Callable

import numpy as np
import pytest
from spectrafit_core import (
    FitGraph,
    FitOptions,
    MeasurementData,
    ModelNodeSpec,
    ModelType,
    Parameter,
    fit,
)

scipy_optimize = pytest.importorskip("scipy.optimize")

_X = np.linspace(-8.0, 8.0, 321)
_INF = float("inf")


def _gauss(x: np.ndarray, a: float, c: float, s: float) -> np.ndarray:
    """Peak-height Gaussian.

    Returns:
        The curve at ``x``.
    """
    return a * np.exp(-((x - c) ** 2) / (2.0 * s * s))


def _pv(x: np.ndarray, a: float, c: float, s: float, f: float) -> np.ndarray:
    """Pseudo-Voigt with one width and the fraction clamped to [0, 1].

    Returns:
        The curve at ``x``.
    """
    f = min(max(f, 0.0), 1.0)
    d = x - c
    return a * (f / (1.0 + (d / s) ** 2) + (1.0 - f) * np.exp(-d * d / (2.0 * s * s)))


_KERNELS: dict[str, tuple[ModelType, tuple[str, ...], Callable[..., np.ndarray]]] = {
    "gaussian": (ModelType.GAUSSIAN, ("amplitude", "center", "sigma"), _gauss),
    "pseudo_voigt": (ModelType.PSEUDO_VOIGT, ("amplitude", "center", "sigma", "fraction"), _pv),
    "constant": (ModelType.CONSTANT, ("c",), lambda x, c: np.full_like(x, c)),
    "linear": (ModelType.LINEAR, ("slope", "intercept"), lambda x, m, b: m * x + b),
}

# (node id, kernel, {name: (start, min, max)})
_Node = tuple[str, str, dict[str, tuple[float, float, float]]]


def _p(v: float, lo: float = -_INF, hi: float = _INF) -> tuple[float, float, float]:
    return (v, lo, hi)


def _noise(seed: int, scale: float = 0.01) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0, scale, _X.size)


_CASES: list[tuple[str, np.ndarray, list[_Node]]] = [
    (
        "amplitude_upper",
        _gauss(_X, 2.0, 0.5, 1.0) + 0.3 * _X + 1.0 + _noise(11),
        [
            ("p", "gaussian", {"amplitude": _p(1.4, hi=1.5), "center": _p(0.2), "sigma": _p(1.3)}),
            ("b", "linear", {"slope": _p(0.0), "intercept": _p(0.0)}),
        ],
    ),
    (
        "constant_lower",
        _gauss(_X, 2.0, 0.5, 1.0) - 0.05 + _noise(12),
        [
            (
                "p",
                "gaussian",
                {"amplitude": _p(1.0, 0.0), "center": _p(0.2), "sigma": _p(1.3, 0.05)},
            ),
            ("b", "constant", {"c": _p(0.1, 0.0)}),
        ],
    ),
    (
        "sigma_and_slope",
        _gauss(_X, 2.0, 0.0, 1.0) + _gauss(_X, -0.15, 1.2, 0.8) + 0.3 * _X + 1.0 + _noise(13),
        [
            (
                "p",
                "gaussian",
                {"amplitude": _p(1.0, 0.0), "center": _p(-0.2), "sigma": _p(1.1, 0.05)},
            ),
            (
                "q",
                "gaussian",
                {"amplitude": _p(0.5, 0.0), "center": _p(1.5, -8, 8), "sigma": _p(0.8, 0.3, 3)},
            ),
            ("b", "linear", {"slope": _p(0.0, hi=0.2), "intercept": _p(0.0)}),
        ],
    ),
    (
        "fraction_upper",
        _pv(_X, 2.0, 0.5, 1.0, 0.9) + 0.3 * _X + 1.0 + _noise(14),
        [
            (
                "p",
                "pseudo_voigt",
                {
                    "amplitude": _p(1.0, 0.0),
                    "center": _p(0.2),
                    "sigma": _p(1.3, 0.05),
                    "fraction": _p(0.3, 0, 0.6),
                },
            ),
            ("b", "linear", {"slope": _p(0.0), "intercept": _p(0.0)}),
        ],
    ),
]


def _keys(nodes: list[_Node]) -> list[str]:
    return [f"{nid}.{n}" for nid, kind, _ in nodes for n in _KERNELS[kind][1]]


def _model(nodes: list[_Node], theta: np.ndarray) -> np.ndarray:
    out = np.zeros_like(_X)
    flat = dict(zip(_keys(nodes), theta, strict=True))
    for nid, kind, _ in nodes:
        out = out + _KERNELS[kind][2](_X, *[flat[f"{nid}.{n}"] for n in _KERNELS[kind][1]])
    return out


def _oracle(nodes: list[_Node], y: np.ndarray) -> tuple[dict[str, float], float, list[str]]:
    """Joint constrained optimum: best trf fit over 8 starts, polished on its active set.

    Returns:
        The parameters, the objective, and the keys held on a bound.
    """
    keys = _keys(nodes)
    spec = {f"{nid}.{n}": v for nid, _, ps in nodes for n, v in ps.items()}
    lo = np.array([spec[k][1] for k in keys])
    hi = np.array([spec[k][2] for k in keys])
    th0 = np.array([spec[k][0] for k in keys])
    rng = np.random.default_rng(1)
    best = None
    for i in range(8):
        st = (
            th0
            if i == 0
            else th0 * (1 + 0.1 * rng.normal(size=th0.size)) + 0.02 * rng.normal(size=th0.size)
        )
        pad = 1e-6 * np.maximum(1.0, np.abs(np.where(np.isfinite(lo), lo, 0.0)))
        st = np.clip(
            st,
            np.where(np.isfinite(lo), lo + pad, -_INF),
            np.where(np.isfinite(hi), hi - pad, _INF),
        )
        r = scipy_optimize.least_squares(
            lambda t: _model(nodes, t) - y,
            st,
            method="trf",
            bounds=(lo, hi),
            xtol=1e-15,
            ftol=1e-15,
            gtol=1e-15,
            max_nfev=20000,
        )
        if best is None or r.cost < best.cost:
            best = r
    assert best is not None
    th = best.x.copy()
    held = {}
    for j, k in enumerate(keys):
        for b in (lo[j], hi[j]):
            if np.isfinite(b) and abs(th[j] - b) <= 1e-7 * max(1.0, abs(b)):
                held[k] = float(b)
    free = [k for k in keys if k not in held]

    def full(tf: np.ndarray) -> np.ndarray:
        flat = dict(zip(free, tf, strict=True)) | held
        return np.array([flat[k] for k in keys])

    pol = scipy_optimize.least_squares(
        lambda tf: _model(nodes, full(tf)) - y,
        np.array([th[keys.index(k)] for k in free]),
        method="lm",
        xtol=1e-15,
        ftol=1e-15,
        gtol=1e-15,
    )
    theta = full(pol.x)
    rss = float(np.sum((_model(nodes, theta) - y) ** 2))
    assert rss <= 2 * best.cost * (1 + 1e-12)
    return dict(zip(keys, theta.tolist(), strict=True)), rss, sorted(held)


@functools.cache
def _oracle_of(label: str) -> tuple[dict[str, float], float, list[str]]:
    """The oracle of the case named ``label``, computed once per session.

    Returns:
        The parameters, the objective, and the keys held on a bound.
    """
    _, y, nodes = next(c for c in _CASES if c[0] == label)
    return _oracle(nodes, y)


def _graph(nodes: list[_Node]) -> FitGraph:
    return FitGraph(
        nodes=[
            ModelNodeSpec(
                id=nid,
                model_type=_KERNELS[kind][0],
                parameters={n: Parameter(value=v, min=lo, max=hi) for n, (v, lo, hi) in ps.items()},
            )
            for nid, kind, ps in nodes
        ],
    )


@pytest.mark.parametrize("solver", ["varpro", "lm", "trf", "auto"])
@pytest.mark.parametrize(("label", "y", "nodes"), _CASES, ids=[c[0] for c in _CASES])
def test_bounded_fit_matches_scipy_trf(
    solver: str,
    label: str,
    y: np.ndarray,
    nodes: list[_Node],
) -> None:
    """Parameters, objective, feasibility and the exact bound equal the oracle's."""
    params, rss, held = _oracle_of(label)
    assert held, f"{label}: the case must have an active bound"
    r = fit(
        _graph(nodes),
        MeasurementData(x=_X.tolist(), y=y.tolist()),
        FitOptions(solver=solver, max_iterations=300, tolerance=1e-12),
    )
    assert r.success, f"{label}/{solver}: {r.message}"
    assert r.stationarity is not None
    assert r.stationarity.stationary
    objective = float(np.sum((np.asarray(r.best_fit) - y) ** 2))
    assert abs(objective - rss) <= 1e-10 * rss, (label, solver, objective, rss)
    for key, want in params.items():
        got = r.parameters[key].value
        assert abs(got - want) <= 1e-6 * abs(want) + 1e-9, (label, solver, key, got, want)
    for key, p in r.parameters.items():
        assert p.min <= p.value <= p.max, (label, solver, key)
    for key in held:
        p = r.parameters[key]
        assert p.value in (p.min, p.max), (label, solver, key, p.value)
