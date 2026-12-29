"""Crossed bounds through the JSON and array entry points are a typed ``SpecError``.

The Pydantic ``Parameter`` rejects ``min > max``, but a request that reaches
``_core`` directly skipped that check: crossed bounds reached a solver's clamp
and raised ``InternalError`` (a Rust panic) on every solver but ``varpro``,
which returned a result. Every entry point now rejects them before any solver
runs, with ``kind == "invalid_bounds"`` and the node and parameter named.
Equal bounds are allowed, and fixed parameters are checked too, as in Python.

A start outside its bounds is not rejected: the engine projects it onto them.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from spectrafit_core import FitOptions, Parameter, SpecError, _core

SOLVERS = [
    "lm",
    "lm-legacy",
    "trf",
    "geodesic",
    "dogleg",
    "newton-cg",
    "global",
    "auto",
    "irls:huber",
    "varpro",
]
X = np.linspace(-6.0, 6.0, 61)
Y = 2.0 * np.exp(-0.5 * (X - 0.5) ** 2) + 1.0 + 0.01 * np.sin(1.7 * np.arange(X.size))
MESSAGE = "invalid bounds of 'p.center': min (2.0) must not exceed max (1.0)"


def _par(
    value: float,
    lo: float | None = None,
    hi: float | None = None,
    *,
    vary: bool = True,
) -> dict[str, object]:
    return {"value": value, "min": lo, "max": hi, "vary": vary}


def _graph(center: dict[str, object]) -> str:
    return json.dumps(
        {
            "schema_version": "0.1",
            "expr_edges": [],
            "nodes": [
                {
                    "id": "p",
                    "model_type": "gaussian",
                    "parameters": {"amplitude": _par(1.6), "center": center, "sigma": _par(1.3)},
                },
                {"id": "k", "model_type": "constant", "parameters": {"c": _par(0.5)}},
            ],
        },
    )


def _opts(solver: str) -> str:
    return FitOptions(solver=solver).model_dump_json()


def _assert_invalid_bounds(err: SpecError) -> None:
    assert (err.kind, err.node, err.param) == ("invalid_bounds", "p", "center")
    assert str(err) == MESSAGE
    assert isinstance(err, ValueError)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("start", [1.5, 2.0, 1.0, 0.0])
def test_fit_arrays_rejects_crossed_bounds(solver: str, start: float) -> None:
    with pytest.raises(SpecError) as info:
        _core.fit_arrays(_graph(_par(start, 2.0, 1.0)), X, Y, None, [X.size], 1, _opts(solver))
    _assert_invalid_bounds(info.value)


@pytest.mark.parametrize("solver", SOLVERS)
def test_every_other_entry_point_rejects_crossed_bounds(solver: str) -> None:
    graph = _graph(_par(1.5, 2.0, 1.0))
    data = json.dumps({"x": [[v] for v in X.tolist()], "y": Y.tolist()})
    starts = np.array([[0.5, 1.6, 1.5, 1.3], [0.5, 1.6, 1.0, 1.3]])
    calls = [
        lambda: _core.fit(graph, data, _opts(solver)),
        lambda: _core.fit_arrays_numpy(graph, X, Y, None, [X.size], 1, _opts(solver)),
        lambda: _core.fit_arrays_batch(
            graph,
            np.tile(X, 2),
            np.tile(Y, 2),
            None,
            [X.size] * 2,
            1,
            _opts(solver),
        ),
        lambda: _core.fit_multistart_arrays(graph, starts, X, Y, None, [X.size], 1, _opts(solver)),
    ]
    for call in calls:
        with pytest.raises(SpecError) as info:
            call()
        _assert_invalid_bounds(info.value)


def test_a_fixed_parameter_with_crossed_bounds_is_rejected() -> None:
    with pytest.raises(SpecError) as info:
        _core.fit_arrays(
            _graph(_par(1.5, 2.0, 1.0, vary=False)),
            X,
            Y,
            None,
            [X.size],
            1,
            _opts("lm"),
        )
    _assert_invalid_bounds(info.value)


def test_the_python_rule_is_the_same() -> None:
    """Pydantic rejects the same bounds and accepts equal ones, as the engine does."""
    with pytest.raises(ValueError, match=r"min \(2.0\) must not exceed max \(1.0\)"):
        Parameter(value=1.5, min=2.0, max=1.0)
    Parameter(value=0.5, min=0.5, max=0.5)


@pytest.mark.parametrize("solver", SOLVERS)
def test_equal_bounds_and_an_outside_start_still_fit(solver: str) -> None:
    """Equal bounds hold the parameter; a start outside its bounds is projected, not rejected."""
    for center in (_par(0.5, 0.5, 0.5), _par(3.0, -1.0, 1.0)):
        result = json.loads(
            _core.fit_arrays(_graph(center), X, Y, None, [X.size], 1, _opts(solver)),
        )
        value = result["parameters"]["p.center"]["value"]
        assert center["min"] <= value <= center["max"]
        assert np.isfinite(result["chi2"])
