r"""``success=True`` from every core solver implies a stationary endpoint.

A fit that reports ``success=True`` claims that a convergence test fired at a
local minimum. This test checks that claim from outside the solver, on a measured
spectrum: the Fe $L_{2,3}$ edge of Fe$_2$O$_3$ (EELS Data Base, ODbL; licence and
attribution in ``reproducibility/spectra/eelsdb-fe2o3-l23/README.md``) between
700 and 735 eV, fitted with a constant background, two arctangent edge steps and
nine Gaussian white lines, with the bounds of the EELS solver cross-check. The
``constrained`` model adds the four expression edges of that cross-check (the
$L_2$ step is half the $L_3$ step, both steps share one width, each step sits at
the centre of its main white line). The ``unbounded`` model is the ``free`` model
without any bound: it is separable, untied and unbounded, so ``auto`` routes it
to variable projection, while the two bounded models go to ``trf``.

Stationarity is measured as in the cross-check. Let $\theta$ be the free
parameters at the endpoint, $r = y - f(\theta)$ the residual returned by the fit
(checked against an independent numpy evaluation of the model) and $w$ the
per-point weights of the objective the solver minimises. $J$ is the
central-difference Jacobian of the numpy model with step
$h_i = 6.06 \times 10^{-6} s_i$, $s_i = \max(|\theta_i|, 10^{-3})$, its columns
scaled by $s_i$; the fit result carries no Jacobian, so the test computes its own.
A component at an active bound (within $10^{-4}$ of the bound span) whose
gradient points out of the feasible set is held and its column removed. With
$r_w = w^{1/2} r$, $J_w = w^{1/2} J$ and $\delta = \arg\min_d \lVert J_w d - r_w
\rVert$ the Gauss-Newton step, the predicted decrease relative to the weighted
residual sum of squares is

$$
g_{\mathrm{GN}} = \frac{\lVert J_w \delta \rVert^2}{\lVert r_w \rVert^2}
= \frac{\lVert P_{J_w} r_w \rVert^2}{\lVert r_w \rVert^2},
$$

and an endpoint is stationary when $g_{\mathrm{GN}} \le 10^{-6}$.

For least squares $w = 1$ (no $\sigma$ is passed). For IRLS the objective is
the M-estimator of Huber (1964), Tukey's bisquare (Beaton and Tukey 1974) or the
Cauchy loss (Holland and Welsch 1977). Its estimating equations
$\sum_i \psi(r_i/s)\,\partial f_i/\partial\theta = 0$ are the stationarity
condition of the weighted problem with $w_i = \psi(u_i)/u_i$ evaluated at the
endpoint's own standardised residuals $u_i = r_i/s$, where the robust scale is
$s = \operatorname{median}_i |r_i| / 0.6745$ and the tuning constants are 1.345,
4.685 and 2.385. A success therefore has to be a fixed point of the reweighting,
not only a stationary point of its last weighted pass.

Two checks run on every ``success=True`` endpoint: the engine's own record
(``FitResult.stationarity.stationary``) and the independent measure above.

The cases are five fixed starts of the cross-check (the seeded starts are read
from ``eels_crosscheck_starts.json`` next to this file; ``default`` is the default
guess) plus the ``unbounded`` default start, for every solver string. In the
cross-check (wheel 0.1.2, ``lm``) every one of the four seeded starts ended with
``success=True`` and $g_{\mathrm{GN}}$ between $3 \times 10^{-3}$ and $0.81$;
``multistart_29`` (constrained) is one of the five soft stops upgraded to success
by the $r^2 \ge 0.9$ rule. ``varpro`` does not accept expression ties: on the
``constrained`` model it must refuse with a typed error, recorded here as not
applicable rather than skipped.

The IRLS solvers stop after 100 reweighting passes whether or not the weights
have settled. The engine measures their end point at the weights recomputed from
the returned residuals, as this test does, and refuses a capped fit that is not
stationary there, so no start is exempt. A larger set of IRLS starts is in
``test_irls_success_implies_stationary.py``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from _pytest.mark.structures import ParameterSet
from spectrafit_core import (
    FitOptions,
    MeasurementData,
    arctan_step,
    compose,
    constant,
    fit,
    gaussian,
)
from spectrafit_core.exceptions import SpecError

REPO_ROOT = Path(__file__).resolve().parents[2]
SPECTRUM = REPO_ROOT / "reproducibility" / "spectra" / "eelsdb-fe2o3-l23" / "DspecTi3wqG.msa"
SPECTRUM_SHA256 = "28e88f85350c353f524c828740c533312dc897505410ac940cd544060df963d4"
STARTS = Path(__file__).with_name("eels_crosscheck_starts.json")
WINDOW_EV = (700.0, 735.0)

SOLVERS = (
    "lm",
    "trf",
    "geodesic",
    "lm-legacy",
    "dogleg",
    "newton-cg",
    "irls:huber",
    "irls:bisquare",
    "irls:cauchy",
    "varpro",
    "auto",
    "global",
)
# (model, start). Termination reason and GN decrease of the cross-check (lm) in the comment.
CASES = (
    ("free", "multistart_0"),  # converged_xtol, 0.69
    ("free", "multistart_3"),  # converged_ftol, 0.69
    ("free", "default"),  # converged_ftol, 0.053
    ("constrained", "multistart_25"),  # converged_xtol, 0.0029
    ("constrained", "multistart_29"),  # no_improvement_possible upgraded at r^2 0.9128, 0.81
    ("unbounded", "default"),  # separable, untied, unbounded: auto routes to varpro
)
NOT_APPLICABLE = {
    ("varpro", "constrained"): "tied",
}

GN_TOL = 1e-6  # stationary: Gauss-Newton predicted decrease / RSS <= this
H_REL, THETA_FLOOR = 6.06e-6, 1e-3  # central-difference step, relative to max(|theta|, floor)
AT_BOUND_REL = 1e-4  # active bound, relative to the bound span
MAD_CONSISTENCY = 0.6745  # median |r| / this estimates sigma under normality
GLOBAL_SEED = 0

# (node id, centre, height, width) starting values and the bound rule of the cross-check.
L3_LINES = (
    ("l3_a", 708.9, 4000.0, 0.4),
    ("l3_b", 709.3, 15000.0, 0.4),
    ("l3_c", 710.8, 28000.0, 0.6),
    ("l3_d", 712.2, 9000.0, 0.9),
    ("l3_e", 713.8, 5000.0, 1.2),
    ("l3_s", 716.5, 1500.0, 2.0),
)
L2_LINES = (
    ("l2_a", 722.3, 4000.0, 0.6),
    ("l2_b", 723.8, 4000.0, 0.9),
    ("l2_c", 725.2, 2000.0, 1.2),
)
Tie = tuple[str, Callable[[dict[str, float]], float]]
# target <- (expression, the same relation evaluated on a parameter dict)
TIES: dict[str, Tie] = {
    "step_l2.amplitude": ("step_l3.amplitude / 2", lambda p: p["step_l3.amplitude"] / 2),
    "step_l2.sigma": ("step_l3.sigma", lambda p: p["step_l3.sigma"]),
    "step_l3.center": ("l3_c.center", lambda p: p["l3_c.center"]),
    "step_l2.center": ("l2_b.center", lambda p: p["l2_b.center"]),
}
NO_TIES: dict[str, Tie] = {}
INF = float("inf")
# Node factory by node id; every other node is a Gaussian white line.
FACTORIES = {"bg": constant, "step_l3": arctan_step, "step_l2": arctan_step}


def _param_table() -> list[tuple[str, float, float, float]]:
    """(key, default start, lower, upper) in node order; an open side is ``inf``."""
    rows = [
        ("bg.c", 5700.0, 0.0, INF),
        ("step_l3.amplitude", 1900.0, 0.0, INF),
        ("step_l3.center", 710.0, 705.0, 715.0),
        ("step_l3.sigma", 0.6, 0.3, 5.0),
        ("step_l2.amplitude", 950.0, 0.0, INF),
        ("step_l2.center", 723.0, 718.0, 728.0),
        ("step_l2.sigma", 0.6, 0.3, 5.0),
    ]
    for node_id, centre, height, width in L3_LINES + L2_LINES:
        rows += [
            (f"{node_id}.amplitude", height, 0.0, INF),
            (f"{node_id}.center", centre, centre - 1.2, centre + 1.2),
            (f"{node_id}.sigma", width, 0.1, 4.0),
        ]
    return rows


TABLE = _param_table()
KEYS = [key for key, *_ in TABLE]
DEFAULT = {key: default for key, default, _, _ in TABLE}
BOUNDS = {key: (lower, upper) for key, _, lower, upper in TABLE}
OPEN = dict.fromkeys(KEYS, (-INF, INF))


def _bounds(model: str) -> dict[str, tuple[float, float]]:
    return OPEN if model == "unbounded" else BOUNDS


def _ties(model: str) -> dict[str, Tie]:
    return TIES if model == "constrained" else NO_TIES


def _read_window() -> tuple[np.ndarray, np.ndarray]:
    raw = SPECTRUM.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SPECTRUM_SHA256:
        raise ValueError(f"EELS spectrum changed: {SPECTRUM}")
    rows = [
        line.split(",", 1)
        for line in raw.decode("latin-1").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    x = np.array([float(a) for a, _ in rows])
    y = np.array([float(b) for _, b in rows])
    keep = (x >= WINDOW_EV[0]) & (x <= WINDOW_EV[1])
    return x[keep], y[keep]


def _full(values: dict[str, float], tied: dict[str, Tie]) -> dict[str, float]:
    """All parameters, the tied ones recomputed from their expressions."""
    p = {key: float(values[key]) for key in KEYS}
    for target, (_, relation) in tied.items():
        p[target] = relation(p)
    return p


def _graph(start: dict[str, float], model: str):
    bounds, tied = _bounds(model), _ties(model)
    nodes = []
    for node_id in dict.fromkeys(key.split(".", 1)[0] for key in KEYS):
        factory = FACTORIES.get(node_id, gaussian)
        kwargs: dict[str, float] = {}
        for key in (k for k in KEYS if k.startswith(f"{node_id}.")):
            name = key.split(".", 1)[1]
            lower, upper = bounds[key]
            kwargs[name] = start[key]
            if np.isfinite(lower):
                kwargs[f"{name}_min"] = lower
            if np.isfinite(upper):
                kwargs[f"{name}_max"] = upper
        nodes.append(factory(node_id, **kwargs))
    builder = compose(nodes)
    for target, (expression, _) in tied.items():
        builder = builder.bind(expression, to=target)
    return builder.build()


def _model(x: np.ndarray, p: dict[str, float]) -> np.ndarray:
    """The fitted model in numpy, independent of the library under test."""
    out = np.full_like(x, p["bg.c"])
    for step in ("step_l3", "step_l2"):
        z = (x - p[f"{step}.center"]) / p[f"{step}.sigma"]
        out = out + p[f"{step}.amplitude"] * (0.5 + np.arctan(z) / np.pi)
    for node_id, *_ in L3_LINES + L2_LINES:
        z = (x - p[f"{node_id}.center"]) / p[f"{node_id}.sigma"]
        out = out + p[f"{node_id}.amplitude"] * np.exp(-0.5 * z**2)
    return out


def _active(p: dict[str, float], free: list[str], model: str) -> dict[str, str]:
    bounds = _bounds(model)
    out = {}
    for key in free:
        lower, upper = bounds[key]
        two_sided = np.isfinite(lower) and np.isfinite(upper)
        tol = AT_BOUND_REL * ((upper - lower) if two_sided else max(abs(DEFAULT[key]), 1.0))
        out[key] = "lower" if p[key] - lower <= tol else "upper" if upper - p[key] <= tol else ""
    return {key: side for key, side in out.items() if side}


def robust_weights(solver: str, r: np.ndarray) -> np.ndarray:
    r"""Per-point weights $w_i$ of the objective ``solver`` minimises, at residual ``r``.

    Least squares: 1. IRLS: $\psi(u)/u$ at $u = r/s$, $s$ the MAD scale.
    """
    if not solver.startswith("irls"):
        return np.ones_like(r)
    scale = max(float(np.median(np.abs(r))) / MAD_CONSISTENCY, 1e-12)
    u = np.abs(r / scale)
    match solver:
        case "irls:huber":
            k = 1.345
            return np.where(u <= k, 1.0, k / np.maximum(u, k))
        case "irls:bisquare":
            c = 4.685
            return np.where(u < c, (1.0 - (u / c) ** 2) ** 2, 0.0)
        case "irls:cauchy":
            gamma = 2.385
            return 1.0 / (1.0 + (u / gamma) ** 2)
        case _:
            raise ValueError(f"no weight function for {solver}")


def gn_decrease_rel(
    x: np.ndarray,
    r: np.ndarray,
    w: np.ndarray,
    p: dict[str, float],
    model: str,
) -> float:
    r"""Gauss-Newton predicted decrease $\lVert P_{J_w} r_w \rVert^2 / \lVert r_w \rVert^2$."""
    tied = _ties(model)
    free = [key for key in KEYS if key not in tied]
    theta = np.array([p[key] for key in free])
    scale = np.maximum(np.abs(theta), THETA_FLOOR)
    h = H_REL * scale

    def at(t: np.ndarray) -> dict[str, float]:
        return _full(dict(p) | dict(zip(free, map(float, t), strict=True)), tied)

    sqrt_w = np.sqrt(w)
    r_w = sqrt_w * r
    rss = float(r_w @ r_w)
    jac = np.empty((r.size, theta.size))
    for i in range(theta.size):
        up, down = theta.copy(), theta.copy()
        up[i] += h[i]
        down[i] -= h[i]
        jac[:, i] = (_model(x, at(up)) - _model(x, at(down))) / (2.0 * h[i])
    jac_w = jac * sqrt_w[:, None]
    grad = -2.0 * jac_w.T @ r_w
    active = _active(p, free, model)
    held = np.array(
        [
            (active.get(key) == "lower" and grad[i] > 0)
            or (active.get(key) == "upper" and grad[i] < 0)
            for i, key in enumerate(free)
        ],
        dtype=bool,
    )
    js = jac_w[:, ~held] * scale[~held]
    step, *_ = np.linalg.lstsq(js, r_w, rcond=None)
    return float(np.sum((js @ step) ** 2) / rss)


@pytest.fixture(scope="module")
def eels() -> tuple[np.ndarray, np.ndarray]:
    """The EELS window, read once per module after its checksum is verified."""
    return _read_window()


@pytest.fixture(scope="module")
def starts() -> dict[str, dict[str, float]]:
    """The seeded cross-check starts plus the default guess, by label."""
    seeded: dict[str, dict[str, float]] = json.loads(STARTS.read_text())["starts"]
    return seeded | {"default": DEFAULT}


def _options(solver: str) -> FitOptions:
    return FitOptions(solver=solver, seed=GLOBAL_SEED if solver == "global" else None)


def _cases() -> list[ParameterSet]:
    return [
        pytest.param(solver, model, label, id=f"{solver}-{model}-{label}")
        for solver in SOLVERS
        for model, label in CASES
    ]


@pytest.mark.parametrize(("solver", "model", "label"), _cases())
def test_success_implies_stationary(
    solver: str,
    model: str,
    label: str,
    eels: tuple[np.ndarray, np.ndarray],
    starts: dict[str, dict[str, float]],
) -> None:
    x, y = eels
    data = MeasurementData(x=x.tolist(), y=y.tolist())
    graph = _graph(_full(starts[label], _ties(model)), model)

    if (solver, model) in NOT_APPLICABLE:
        with pytest.raises(SpecError, match=NOT_APPLICABLE[(solver, model)]):
            fit(graph, data, _options(solver))
        return

    result = fit(graph, data, _options(solver))
    if not result.success:
        return

    p = {key: float(result.parameters[key].value) for key in KEYS}
    assert all(np.isfinite(v) for v in p.values()), f"success with a non-finite parameter: {p}"
    r = np.asarray(result.residuals, dtype=float)
    np.testing.assert_allclose(r, y - _model(x, p), rtol=0.0, atol=1e-9 * float(np.max(np.abs(y))))

    record = result.stationarity
    assert record is not None, f"{result.message}: success without a stationarity record"
    assert record.stationary, (
        f"{result.message}: the engine's record says not stationary "
        f"(GN {record.gn_decrease_rel}, tolerance {record.tolerance:g})"
    )

    gn = gn_decrease_rel(x, r, robust_weights(solver, r), p, model)
    assert gn <= GN_TOL, (
        f"{result.message}: Gauss-Newton predicted decrease / RSS {gn:.3g} > {GN_TOL:g} "
        f"(engine record {record.gn_decrease_rel})"
    )
