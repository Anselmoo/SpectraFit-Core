r"""The global solver with ``seed=42`` reproduces a fit recorded before seeds existed.

The record was taken from the engine of an earlier version, whose
``solver="global"`` had the fixed seed 42 built in. Parameters, $\chi^2$ and the
iteration count of the same request with ``seed=42`` are compared bit for bit.

The data is a Lorentzian-like peak built from arithmetic only, so that the
request itself is the same on every machine. The engine's results are bit for
bit reproducible on one platform, so the test runs where the record was taken.

The same request also shows which solvers write an ``rng`` record into the raw
result: ``global`` does, the results of the deterministic solvers carry none.
"""

from __future__ import annotations

import json
import platform
import sys
from typing import Any

import numpy as np
import pytest
from spectrafit_core import _core

_RECORD = {
    "g.amplitude": "0x1.c92f1383a87f0p+1",
    "g.center": "0x1.9998635747052p-1",
    "g.sigma": "0x1.149a1d6be0cf5p-1",
}
_CHI2 = "0x1.1413303b28727p+2"
_N_ITER = 8


def _fit(seed: int, solver: str = "global") -> dict[str, Any]:
    bounded = {
        "amplitude": (1.0, 0.0, 10.0),
        "center": (-1.0, -3.0, 3.0),
        "sigma": (1.5, 0.1, 3.0),
    }
    parameters = {
        name: {"value": value, "min": low, "max": high, "vary": True}
        for name, (value, low, high) in bounded.items()
    }
    node = {"id": "g", "model_type": "gaussian", "parameters": parameters}
    graph = json.dumps({"schema_version": "0.1", "nodes": [node], "expr_edges": []})
    index = np.arange(80)
    x = (index - 40) * 0.075
    y = 4.0 / (1.0 + ((x - 0.8) / 0.5) * ((x - 0.8) / 0.5)) + ((index * 37) % 11 - 5) * 0.01
    data = json.dumps({"x": [[v] for v in x.tolist()], "y": y.tolist()})
    options = {"solver": solver, "max_iterations": 50, "seed": seed, "tolerance": 1e-8}
    return json.loads(_core.fit(graph, data, json.dumps(options)))


def test_only_the_global_solver_writes_an_rng_record() -> None:
    record = _fit(42)["rng"]
    draws = record.pop("draws")
    assert isinstance(draws, int)
    assert draws > 0
    assert record == {"algorithm": "lcg64_mmix_v1", "seed": 42, "seed_drawn": False}
    for solver in ("lm", "trf", "varpro", "irls:huber"):
        assert _fit(42, solver).get("rng") is None, solver


@pytest.mark.skipif(
    not (sys.platform == "linux" and platform.machine() == "x86_64"),
    reason="the record was taken on Linux x86_64",
)
def test_seed_42_reproduces_the_recorded_fit() -> None:
    result = _fit(42)
    values = {name: float(p["value"]).hex() for name, p in result["parameters"].items()}
    assert values == _RECORD
    assert float(result["chi2"]).hex() == _CHI2
    assert result["n_iter"] == _N_ITER
    assert _fit(43)["parameters"] != result["parameters"]
