r"""The ``true_voigt`` kernel 10 to 100 widths from its centre, against mpmath.

``true_voigt_wings.csv`` holds value and derivatives at 50 digits. A wing is orders of
magnitude below the peak, so every bound here is relative to the entry itself. The kernel
is accurate to a few units in the last place, about $10^{-14}$, which leaves three orders of
magnitude to the bound of $10^{-11}$.

An error of $10^{-6}$ of the peak, about that of a rational approximation of the profile, has to fail
the same checks, and so has a relative error of $10^{-6}$.
"""

from __future__ import annotations

import csv
import json
from functools import cache
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from spectrafit_core import _core

Array = npt.NDArray[np.float64]

_TABLE = Path(__file__).parents[2] / "crates/spectrafit-models/tests/data/true_voigt_wings.csv"
_NAMES = ("amplitude", "center", "sigma", "gamma")
_BOUND = 1e-11
_SIGMA_RATIOS = (0.1, 1.0)
_STEPS = (10, 30, 100)


@cache
def _rows(ratio: float) -> tuple[dict[str, float], Array, Array, Array]:
    r"""Parameters, points, values and Jacobian of the set with $\gamma/\sigma$ of ``ratio``."""
    with _TABLE.open(encoding="utf-8") as file:
        rows = [r for r in csv.DictReader(file) if float(r["p3"]) == ratio * float(r["p2"])]
    params = {name: float(rows[0][f"p{j}"]) for j, name in enumerate(_NAMES)}
    x = np.array([float(r["x"]) for r in rows])
    value = np.array([float(r["f"]) for r in rows])
    jacobian = np.array([[float(r[f"j{j}"]) for j in range(4)] for r in rows])
    return params, x, value, jacobian


def _kernel(params: dict[str, float], x: Array) -> tuple[Array, Array]:
    node = {
        "id": "v",
        "model_type": "true_voigt",
        "parameters": {
            k: {"value": v, "vary": True, "min": None, "max": None} for k, v in params.items()
        },
    }
    graph = {"schema_version": "0.1", "expr_edges": [], "nodes": [node]}
    flat = {f"v.{k}": v for k, v in params.items()}
    data = {"x": [[float(v)] for v in x], "y": [0.0] * x.size}
    value = _core.evaluate(json.dumps(graph), json.dumps(flat), json.dumps(data))
    _, jacobian = _core.kernel_jacobian("true_voigt", json.dumps(params), x)
    return np.array(json.loads(value)), np.asarray(jacobian)


def _relative(got: Array, want: Array) -> float:
    return float(np.max(np.abs(got - want) / np.abs(want)))


@pytest.mark.parametrize("steps", _STEPS)
@pytest.mark.parametrize("ratio", _SIGMA_RATIOS)
def test_the_wings_match_mpmath(ratio: float, steps: int) -> None:
    r"""Both sides at $|x - c| = 10\sigma, 30\sigma, 100\sigma$, to $10^{-11}$ of the value."""
    params, x, value, _ = _rows(ratio)
    distance = np.abs(x - params["center"]) / params["sigma"]
    here = np.isclose(distance, steps, rtol=1e-12, atol=0.0)
    assert np.unique(x[here]).size == 2
    got, _ = _kernel(params, x[here])
    want = value[here]
    assert _relative(got, want) <= _BOUND
    assert _relative(got * (1 + 1e-6), want) > _BOUND
    assert _relative(got + 1e-6 * params["amplitude"], want) > _BOUND


@pytest.mark.parametrize("ratio", _SIGMA_RATIOS)
def test_the_jacobian_matches_mpmath_to_fifty_sigma(ratio: float) -> None:
    r"""Every derivative over $\pm 50\sigma$.

    A derivative that passes through 0 has no relative accuracy there, so $10^{-13}$ of the largest entry
    of the column is allowed on top.
    """
    params, x, _, jacobian = _rows(ratio)
    here = np.abs(x - params["center"]) <= 50 * params["sigma"] * (1 + 1e-12)
    assert here.sum() == 45
    want = jacobian[here]
    allowed = _BOUND * np.abs(want) + 1e-13 * np.abs(want).max(axis=0)
    got = _kernel(params, x[here])[1]
    assert np.all(np.abs(got - want) <= allowed)
    # The bound of an analytic derivative elsewhere is 1e-5; an error of 1e-6 of the column misses that too.
    largest = np.abs(want).max(axis=0)
    wrong = np.abs(got + 1e-6 * largest - want)
    assert np.all(np.any(wrong > 1e-5 * np.abs(want) + 1e-9 * largest, axis=0))
