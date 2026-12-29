r"""One set of probe graphs through ``FitGraph``, ``fit_arrays`` and ``evaluate``.

Each probe is refused with a typed error on all routes that see it, or accepted
on all of them; none ends in a Rust panic. Two accepted probes are controls:
nodes that refer to each other through different parameters are no cycle, and a
start outside its bounds is fitted from the bound.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError
from spectrafit_core import FitGraph, _core
from spectrafit_core.exceptions import ParseError, SpecError

_X = np.linspace(-6.0, 6.0, 121)
_TRUTH = {"a": (2.0, -1.5, 0.8), "b": (1.0, 1.5, 0.8)}
_Y = np.sum([a * np.exp(-0.5 * ((_X - c) / s) ** 2) for a, c, s in _TRUTH.values()], axis=0)
_OPTIONS = json.dumps({"solver": "trf", "max_iterations": 200, "tolerance": 1e-12})
Json = dict[str, Any]


def _graph(ties: tuple[tuple[str, str], ...] = (), **changes: Json) -> Json:
    """Gaussians ``a`` and ``b`` near the truth, with ties and ``node__param`` updates."""
    start = {"a": (1.6, -1.3, 1.0), "b": (0.8, 1.4, 1.0)}
    nodes = {
        node: {
            name: {"value": value, "min": None, "max": None, "vary": True}
            for name, value in zip(("amplitude", "center", "sigma"), values, strict=True)
        }
        for node, values in start.items()
    }
    for key, fields in changes.items():
        node, name = key.split("__")
        nodes[node].setdefault(name, {"value": 1.0, "min": None, "max": None, "vary": True})
        nodes[node][name].update(fields)
    return {
        "schema_version": "0.1",
        "nodes": [
            {"id": node, "model_type": "gaussian", "parameters": parameters}
            for node, parameters in nodes.items()
        ],
        "expr_edges": [
            {
                "target_node": target.split(".")[0],
                "target_param": target.split(".")[1],
                "expression": expression,
            }
            for target, expression in ties
        ],
    }


def _fit(graph: Json) -> Json:
    return json.loads(
        _core.fit_arrays(json.dumps(graph), _X, _Y, None, [_X.size], 1, _OPTIONS),
    )


def _evaluate(graph: Json) -> str:
    params = {f"{n}.{p}": 1.0 for n in _TRUTH for p in ("amplitude", "center", "sigma")}
    data = json.dumps({"x": [[v] for v in _X.tolist()], "y": _Y.tolist()})
    return _core.evaluate(json.dumps(graph), json.dumps(params), data)


_REFUSED = {
    "unknown-parameter": (_graph(a__bogus={}), "unknown_parameter"),
    "unknown-tie-reference": (_graph((("b.sigma", "a.width"),)), "unknown_tie_reference"),
    "unknown-tie-target-node": (_graph((("ghost.sigma", "a.sigma"),)), "unknown_tie_target"),
    "unknown-tie-target-parameter": (_graph((("b.width", "a.sigma"),)), "unknown_tie_target"),
    "cycle": (
        _graph((("a.amplitude", "b.amplitude"), ("b.amplitude", "a.amplitude"))),
        "cycle",
    ),
    "inverted-bounds": (_graph(a__center={"min": 5.0, "max": 1.0}), "invalid_bounds"),
    "scale-negative": (_graph(a__sigma={"scale": -1.0}), "invalid_scale"),
    "scale-zero": (_graph(a__sigma={"scale": 0.0}), "invalid_scale"),
}


@pytest.mark.parametrize("call", [_fit, _evaluate], ids=["fit_arrays", "evaluate"])
@pytest.mark.parametrize("probe", _REFUSED)
def test_a_refused_probe_is_a_typed_error(probe: str, call: Any) -> None:
    graph, kind = _REFUSED[probe]
    with pytest.raises(SpecError) as info:
        call(graph)
    assert info.value.kind == kind
    with pytest.raises(ValidationError):
        FitGraph.model_validate(graph)


@pytest.mark.parametrize("call", [_fit, _evaluate], ids=["fit_arrays", "evaluate"])
def test_a_nan_scale_is_a_typed_error(call: Any) -> None:
    """JSON has no NaN, so the parser refuses it before the graph rules see it."""
    graph = _graph(a__sigma={"scale": float("nan")})
    with pytest.raises(ParseError):
        call(graph)
    with pytest.raises(ValidationError):
        FitGraph.model_validate(graph)


def test_ties_between_two_nodes_in_both_directions_are_accepted() -> None:
    """``a.sigma`` follows ``b`` and ``b.amplitude`` follows ``a``: no cycle of parameters."""
    graph = _graph((("a.sigma", "b.sigma"), ("b.amplitude", "a.amplitude * 0.5")))
    FitGraph.model_validate(graph)
    _evaluate(graph)
    result = _fit(graph)
    assert result["success"] is True
    for node, truth in _TRUTH.items():
        for name, value in zip(("amplitude", "center", "sigma"), truth, strict=True):
            fitted = result["parameters"][f"{node}.{name}"]["value"]
            assert fitted == pytest.approx(value, abs=1e-6), (node, name)


def test_a_start_outside_its_bounds_is_fitted_from_the_bound() -> None:
    """The bound lies on the flank of the peak, so every platform finds the same minimum."""
    bounds = {"min": 0.0, "max": 3.0}
    outside = _graph(b__center={"value": 50.0, **bounds})
    at_bound = _graph(b__center={"value": 3.0, **bounds})
    FitGraph.model_validate(outside)
    _evaluate(outside)
    result = _fit(outside)
    reference = _fit(at_bound)
    assert result["cost_history"] == reference["cost_history"]
    assert result["parameters"] == reference["parameters"]
    assert result["n_iter"] == reference["n_iter"]
    assert result["parameters"]["b.center"]["value"] == pytest.approx(1.5, abs=1e-6)
