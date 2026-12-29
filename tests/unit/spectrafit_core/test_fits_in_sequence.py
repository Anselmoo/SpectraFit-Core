"""A fit does not depend on the fits before it in the process.

The engine keeps the structure of a graph for the next graph that differs in numbers only. Each
fit of a series with other fixed parameters, bounds and starts therefore has to give the bits it
gives in a process of its own.
"""

from __future__ import annotations

import json
import subprocess
import sys

SCRIPT = """
import json, sys
import numpy as np
from spectrafit_core import FitGraph, FitOptions, MeasurementData, ModelNodeSpec, Parameter, fit

x = np.linspace(-4.0, 4.0, 70)
y = 2 * np.exp(-0.5 * ((x + 1) / 0.6) ** 2) + np.exp(-0.5 * ((x - 1.5) / 0.6) ** 2)
data = MeasurementData(x=x.tolist(), y=(y + 0.01 * np.sin(7 * x)).tolist())

def result(i):
    def peak(node, center):
        return ModelNodeSpec(
            id=node,
            model_type="gaussian",
            parameters={
                "amplitude": Parameter(value=1.0 + i / 10, min=0.0),
                "center": Parameter(value=center, vary=i % 2 == 0, max=center + 1 + i),
            },
            shared={"sigma": "width"},
        )
    width = Parameter(value=0.6 + i / 100, vary=i % 3 != 0, min=0.1)
    graph = FitGraph(nodes=[peak("b", -1.1), peak("a", 1.4)], parameters={"width": width})
    solver = ("lm", "trf", "irls:huber")[i % 3]
    return json.loads(fit(graph, data, FitOptions(solver=solver)).model_dump_json())

print(json.dumps([result(int(i)) for i in sys.argv[1:]]))
"""


def _results(*which: int) -> list[object]:
    command = [sys.executable, "-c", SCRIPT, *map(str, which)]
    done = subprocess.run(command, capture_output=True, text=True, check=True, timeout=120)
    return json.loads(done.stdout)


def test_a_fit_gives_the_bits_it_gives_alone() -> None:
    series = _results(0, 1, 2, 3, 4)
    assert series[1:] == [_results(i)[0] for i in range(1, 5)]
    free = [tuple(result["covariance_param_order"]) for result in series]
    assert len(set(free)) == 4
