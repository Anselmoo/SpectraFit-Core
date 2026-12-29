"""The array functions with no points and an absurd number of coordinates per point.

Without points there is nothing to fit, whatever the number, but memory used to be reserved for
it before that was said: the call panicked or ended the process. Each call therefore runs in its own process.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

_CALL = """
import json
import sys

import numpy as np

from spectrafit_core import FitOptions, SpecError, _core

name, sizes, n_dims = sys.argv[1], json.loads(sys.argv[2]), int(sys.argv[3])
values = {"amplitude": 1.0, "center": 0.0, "sigma": 1.0}
parameters = {k: {"value": v, "min": None, "max": None, "vary": True} for k, v in values.items()}
node = {"id": "g", "model_type": "gaussian", "parameters": parameters}
graph = json.dumps({"schema_version": "0.1", "nodes": [node], "expr_edges": []})
empty = np.zeros(0)
starts = (np.ones((1, 3)),) if name == "fit_multistart_arrays" else ()
options = FitOptions(solver="lm").model_dump_json()
try:
    print(getattr(_core, name)(graph, *starts, empty, empty, None, sizes, n_dims, options))
except SpecError as refusal:
    print(refusal.kind)
"""


def _outcome(name: str, sizes: str, n_dims: int) -> str:
    done = subprocess.run(
        [sys.executable, "-c", _CALL, name, sizes, str(n_dims)],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr[-500:]
    return done.stdout


@pytest.mark.parametrize("sizes", ["[0]", "[0, 0]"])
@pytest.mark.parametrize(
    "name",
    ["fit_arrays", "fit_arrays_numpy", "fit_arrays_batch", "fit_multistart_arrays"],
)
def test_without_points_the_number_of_coordinates_reserves_nothing(name: str, sizes: str) -> None:
    usual = _outcome(name, sizes, 1)
    assert "empty_data" in usual
    for n_dims in (2**58, 2**62):
        assert _outcome(name, sizes, n_dims) == usual
