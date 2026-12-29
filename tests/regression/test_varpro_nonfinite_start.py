r"""A VarPro start at which the model is not finite ends quickly, as ``numerical_error``.

The case: a Gaussian plus a linear background whose Gaussian starts at
``sigma = 0`` with its centre exactly on a data point, so
$(x - c)/\sigma = 0/0$ there and one basis value is NaN. Before the fix,
``solver="varpro"`` and ``"auto"`` did not return (more than 600 s), in a single
fit and inside ``fit_multistart_arrays``: an SVD of a matrix with a NaN entry
does not converge, and the decomposition iterated without a cap. Each fit runs
in a child process with a wall-clock limit, so a hang fails this test instead of
blocking the suite (the call releases the GIL and cannot be interrupted).
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

WALL_CLOCK_S = 60.0

_CHILD = r"""
import json, sys
import numpy as np
from spectrafit_core import _core

solver, bounded, multistart = sys.argv[1], sys.argv[2] == "1", sys.argv[3] == "1"
x = np.linspace(-8.0, 8.0, 151)
assert x[75] == 0.0
y = 2.0 * np.exp(-((x - 0.5) ** 2) / 2.0) + 0.3 * x + 1.0


def par(value, lo=None):
    return {"value": value, "vary": True, "min": lo, "max": None}


graph = json.dumps({"schema_version": "0.1", "expr_edges": [], "nodes": [
    {"id": "p", "model_type": "gaussian", "parameters": {
        "amplitude": par(1.3, -100.0 if bounded else None), "center": par(0.0), "sigma": par(0.0)}},
    {"id": "b", "model_type": "linear", "parameters": {"slope": par(1.6), "intercept": par(0.2)}}]})
options = json.dumps({"solver": solver, "max_iterations": 300, "tolerance": 1e-8})
if multistart:
    keys = ["b.slope", "b.intercept", "p.amplitude", "p.center", "p.sigma"]
    good = {"b.slope": 0.3, "b.intercept": 1.0, "p.amplitude": 1.3, "p.center": 0.4, "p.sigma": 1.3}
    bad = dict(good, **{"p.center": 0.0, "p.sigma": 0.0})
    starts = np.array([[bad[k] for k in keys], [good[k] for k in keys]])
    out = json.loads(_core.fit_multistart_arrays(graph, starts, x, y, None, [x.size], 1, options))
    assert out["free_keys"] == keys, out["free_keys"]
    rows = [row["result"] for row in out["rows"]]
else:
    rows = [json.loads(_core.fit_arrays(graph, x, y, None, [x.size], 1, options))]
print(json.dumps([[r.get("termination"), r["success"], r["message"]] for r in rows]))
"""


@pytest.mark.parametrize(
    ("solver", "bounded"),
    [("varpro", False), ("varpro", True), ("auto", False)],
)
@pytest.mark.parametrize("multistart", [False, True])
def test_sigma_zero_on_a_grid_point_ends_with_numerical_error(
    solver: str,
    *,
    bounded: bool,
    multistart: bool,
) -> None:
    done = subprocess.run(
        [sys.executable, "-c", _CHILD, solver, str(int(bounded)), str(int(multistart))],
        capture_output=True,
        text=True,
        timeout=WALL_CLOCK_S,
        check=True,
    )
    rows: list[list[str | bool | None]] = json.loads(done.stdout)
    assert rows[0] == ["numerical_error", False, "numerical_error"]
    if multistart:
        assert rows[1][1] is True, rows[1]
