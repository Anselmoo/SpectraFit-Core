"""One fit, one result string.

The same 2000-point Gaussian fit run 100 times serially and 100 times from an
8-thread pool through ``_core.fit_arrays`` returns one and the same raw JSON
string: the result maps serialise in key order, independent of the process's
hash seed and of the calling thread.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from spectrafit_core import _core

_OPTIONS = json.dumps({"solver": "lm", "max_iterations": 200, "tolerance": 1e-12})


def _problem() -> tuple[str, np.ndarray, np.ndarray]:
    start = {"sigma": 1.0, "amplitude": 1.0, "center": 0.1}
    graph = {
        "schema_version": "0.1",
        "expr_edges": [],
        "nodes": [
            {
                "id": "g",
                "model_type": "gaussian",
                "parameters": {
                    k: {"value": v, "min": None, "max": None, "vary": True}
                    for k, v in start.items()
                },
            },
            {
                "id": "bg",
                "model_type": "linear",
                "parameters": {
                    k: {"value": v, "min": None, "max": None, "vary": True}
                    for k, v in {"slope": 0.0, "intercept": 0.0}.items()
                },
            },
        ],
    }
    x = np.linspace(-5.0, 5.0, 2000)
    y = 2.0 * np.exp(-((x - 0.3) ** 2) / (2.0 * 1.3**2)) + 0.05 * x + 0.1
    return json.dumps(graph), x, y


def test_raw_result_is_one_string() -> None:
    graph_json, x, y = _problem()

    def run(_: int) -> str:
        return _core.fit_arrays(graph_json, x, y, None, [len(y)], 1, _OPTIONS)

    serial = [run(i) for i in range(100)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        threaded = list(pool.map(run, range(100)))
    assert len(set(serial + threaded)) == 1
    parsed = json.loads(serial[0])
    assert list(parsed["parameters"]) == sorted(parsed["parameters"])
    assert list(parsed["components"]) == sorted(parsed["components"])
