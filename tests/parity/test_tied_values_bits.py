r"""The value a fit reports for a tied parameter is that of its expression, bit for bit.

A solver evaluates the ties from a prepared form at every step. Its last values are
compared with Python's arithmetic on the reported source parameters and with
``evaluate_components``, which reads the expressions anew. The square is $x \cdot x$.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from spectrafit_core import (
    ExprEdge,
    FitGraph,
    FitOptions,
    MeasurementData,
    ModelNodeSpec,
    Parameter,
    evaluate_components,
    fit,
)

type _Ties = tuple[tuple[str, ...], Callable[[float, float, float], float]]
"""The expressions of ``t0``, ``t1``, ... and the value of the last from ``(a, c, s)``."""

_SHAPES: dict[str, _Ties] = {
    "affine": (("2.5 * p.sigma - 0.75",), lambda _a, _c, s: 2.5 * s - 0.75),
    "product": (("p.sigma * p.amplitude",), lambda a, _c, s: s * a),
    "quotient": (("p.center / p.sigma",), lambda _a, c, s: c / s),
    "power": (("sqrt(p.sigma^2 + 0.25)",), lambda _a, _c, s: float(np.sqrt(s * s + 0.25))),
    "two sources": (("p.amplitude + 0.1 * p.center",), lambda a, c, _s: a + 0.1 * c),
    "chain": (
        ("0.3 * p.sigma", "t0.c + p.amplitude", "t1.c / 7"),
        lambda a, _c, s: (0.3 * s + a) / 7.0,
    ),
}
_X = np.linspace(-3.0, 3.0, 13)


@pytest.mark.parametrize("shape", _SHAPES)
def test_tied_values_have_the_bits_of_their_expression(shape: str) -> None:
    """At the end points of 200 short fits from random starts to random data."""
    expressions, value = _SHAPES[shape]
    draw = np.random.default_rng(1)
    moved = 0
    for _ in range(200):
        amplitude, center, sigma = draw.uniform([0.5, -1.0, 0.5], [3.0, 1.0, 2.0])
        start = {
            "amplitude": Parameter(value=amplitude),
            "center": Parameter(value=center),
            "sigma": Parameter(value=sigma, min=0.1),
        }
        nodes = [ModelNodeSpec(id="p", model_type="gaussian", parameters=start)]
        edges = []
        for i, expression in enumerate(expressions):
            level = {"c": Parameter(value=0.0)}
            nodes.append(ModelNodeSpec(id=f"t{i}", model_type="constant", parameters=level))
            edges.append(ExprEdge(target_node=f"t{i}", target_param="c", expression=expression))
        graph = FitGraph(nodes=nodes, expr_edges=edges)
        data = MeasurementData(x=_X.tolist(), y=draw.uniform(0.0, 3.0, _X.size).tolist())
        result = fit(graph, data, FitOptions(solver="lm", max_iterations=3))

        got = {key: parameter.value for key, parameter in result.parameters.items()}
        moved += got["p.sigma"] != sigma
        last = f"t{len(expressions) - 1}"
        want = value(got["p.amplitude"], got["p.center"], got["p.sigma"])
        assert got[f"{last}.c"] == want
        assert evaluate_components(graph, got, data)[last][0] == want
    assert moved > 150, "the solver evaluated the tie away from the start"
