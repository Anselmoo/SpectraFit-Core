r"""A start outside the box: the fit against ``scipy.optimize.least_squares(method="trf")``.

The engine projects a start outside ``[min, max]`` onto the box (it clamps each
value onto the violated bound) before the first evaluation. ``scipy``'s
``least_squares`` refuses such a start (``ValueError: Initial guess is outside
of provided bounds``), so the oracle runs from the same projection,
``np.clip(x0, lb, ub)``, on the model written out in numpy (Gaussian plus
constant, joint parameters), at ``xtol = ftol = gtol = 1e-15``.

For ``solver`` in ``lm``, ``trf``, ``geodesic`` and ``auto``: ``success``, at
least one iteration, every parameter in its box, the minimised objective
$\sum (\hat y - y)^2$ within $10^{-10}$ relative of the oracle's and every
parameter within $10^{-6}$ (absolute) of it. Measured worst cases: $1.9 \cdot
10^{-13}$ and $1.5 \cdot 10^{-7}$; the parameter tolerance is set by scipy's
trust-region-reflective method, whose strictly interior iterates approach an
active bound only asymptotically. The requests go through ``_core.fit_arrays``
as raw JSON.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from spectrafit_core import _core

scipy_optimize = pytest.importorskip("scipy.optimize")

_X = np.linspace(-8.0, 8.0, 241)
_Y = 2.0 * np.exp(-((_X - 0.5) ** 2) / 2.0) + 1.0 + 0.01 * np.sin(1.7 * np.arange(_X.size))
_KEYS = ("p.amplitude", "p.center", "p.sigma", "k.c")
_START = {"p.amplitude": 1.6, "p.center": 0.2, "p.sigma": 1.3, "k.c": 0.0}
_OBJECTIVE_REL = 1e-10
_PARAM_ABS = 1e-6

# (key, start outside the box, min, max)
_CASES: list[tuple[str, float, float | None, float | None]] = [
    ("k.c", 0.0, 1.2, None),
    ("k.c", 0.5, 1.2, 5.0),
    ("k.c", 3.0, None, 0.8),
    ("p.amplitude", 0.5, 2.5, None),
    ("p.amplitude", 3.0, None, 1.5),
]


def _model(theta: np.ndarray) -> np.ndarray:
    """Gaussian (peak height) plus constant at ``_X``.

    Returns:
        The curve.
    """
    a, c, s, k = theta
    return a * np.exp(-((_X - c) ** 2) / (2.0 * s * s)) + k


def _request(key: str, start: float, lo: float | None, hi: float | None) -> str:
    """The graph JSON with ``key`` started at ``start`` in ``[lo, hi]``.

    Returns:
        The serialised graph.
    """

    def par(k: str) -> dict[str, float | bool | None]:
        if k == key:
            return {"value": start, "vary": True, "min": lo, "max": hi}
        return {"value": _START[k], "vary": True, "min": None, "max": None}

    return json.dumps(
        {
            "schema_version": "0.1",
            "expr_edges": [],
            "nodes": [
                {
                    "id": "p",
                    "model_type": "gaussian",
                    "parameters": {n: par(f"p.{n}") for n in ("amplitude", "center", "sigma")},
                },
                {"id": "k", "model_type": "constant", "parameters": {"c": par("k.c")}},
            ],
        },
    )


def _oracle(key: str, start: float, lo: float | None, hi: float | None) -> np.ndarray:
    """``least_squares(method="trf")`` from the projected start.

    Returns:
        The fitted parameters in ``_KEYS`` order.
    """
    lb = np.full(len(_KEYS), -np.inf)
    ub = np.full(len(_KEYS), np.inf)
    i = _KEYS.index(key)
    lb[i] = -np.inf if lo is None else lo
    ub[i] = np.inf if hi is None else hi
    x0 = np.array([start if k == key else _START[k] for k in _KEYS])
    fitted = scipy_optimize.least_squares(
        lambda t: _model(t) - _Y,
        np.clip(x0, lb, ub),
        bounds=(lb, ub),
        method="trf",
        xtol=1e-15,
        ftol=1e-15,
        gtol=1e-15,
    )
    return np.asarray(fitted.x)


@pytest.mark.parametrize("solver", ["lm", "trf", "geodesic", "auto"])
@pytest.mark.parametrize(("key", "start", "lo", "hi"), _CASES)
def test_start_outside_the_box_matches_scipy_from_the_projection(
    solver: str,
    key: str,
    start: float,
    lo: float | None,
    hi: float | None,
) -> None:
    options = json.dumps({"solver": solver, "max_iterations": 300, "tolerance": 1e-12})
    result = json.loads(
        _core.fit_arrays(_request(key, start, lo, hi), _X, _Y, None, [_X.size], 1, options),
    )
    assert result["success"], result["message"]
    assert result["n_iter"] > 0
    theta = np.array([result["parameters"][k]["value"] for k in _KEYS])
    i = _KEYS.index(key)
    assert lo is None or theta[i] >= lo
    assert hi is None or theta[i] <= hi
    want = _oracle(key, start, lo, hi)
    got_rss = float(np.sum((_model(theta) - _Y) ** 2))
    want_rss = float(np.sum((_model(want) - _Y) ** 2))
    assert abs(got_rss - want_rss) <= _OBJECTIVE_REL * want_rss, (got_rss, want_rss)
    np.testing.assert_allclose(theta, want, rtol=0.0, atol=_PARAM_ABS)
