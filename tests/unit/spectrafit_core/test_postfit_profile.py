"""The time after a fit, as ``SPECTRAFIT_PROFILE=1`` prints it.

``benchmark/scenarios/cov_2000x80.json`` describes 20 pseudo-Voigt peaks with 80
free parameters on 2000 points. The engine writes one line with the time of the
covariance and one with that of the derived quantities, so the count of the
second is the number of times they are calculated. The time of the covariance
has no limit here; run this file as a script to print both.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from spectrafit_core import (
    FitGraph,
    FitOptions,
    FitResult,
    MeasurementData,
    ModelNodeSpec,
    Parameter,
    evaluate,
    fit,
)

_SCENARIO = Path(__file__).parents[3] / "benchmark/scenarios/cov_2000x80.json"
_COVARIANCE = re.compile(r"\bcov=([0-9.]+)ms\b.*\bn_free=(\d+) n_points=(\d+)")
_DERIVED = re.compile(r"\bderived=([0-9.]+)ms n_derived=(\d+)")


def _peaks(spec: dict, *, start: bool) -> list[ModelNodeSpec]:
    peaks = spec["peaks"]
    factor = spec["start_factor"] if start else dict.fromkeys(spec["start_factor"], 1.0)
    shift = spec["start_shift_center"] if start else 0.0
    return [
        ModelNodeSpec(
            id=f"p{i:02d}",
            model_type=peaks["model_type"],
            parameters={
                "center": Parameter(value=peaks["first_center"] + i * peaks["spacing"] + shift),
            }
            | {
                name: Parameter(
                    value=factor[name] * (peaks[name]["base"] + i * peaks[name]["step"]),
                )
                for name in factor
            },
        )
        for i in range(peaks["count"])
    ]


def run_scenario() -> FitResult:
    """Fit the scenario in this process."""
    spec = json.loads(_SCENARIO.read_text())
    x = np.linspace(spec["x"]["start"], spec["x"]["stop"], spec["x"]["points"])
    truth = FitGraph(nodes=_peaks(spec, start=False))
    values = {f"{n.id}.{k}": p.value for n in truth.nodes for k, p in n.parameters.items()}
    empty = MeasurementData(x=x.tolist(), y=np.zeros(x.size).tolist())
    noise = spec["noise"]
    y = evaluate(truth, values, empty)
    y = y + noise["sigma"] * np.random.default_rng(noise["seed"]).standard_normal(x.size)
    data = MeasurementData(x=x.tolist(), y=y.tolist(), sigma=[noise["sigma"]] * x.size)
    return fit(FitGraph(nodes=_peaks(spec, start=True)), data, FitOptions(**spec["options"]))


def _profile() -> tuple[int, str]:
    """The iterations of one profiled fit and what it wrote."""
    done = subprocess.run(
        [sys.executable, __file__],
        env=os.environ | {"SPECTRAFIT_PROFILE": "1"},
        capture_output=True,
        text=True,
        check=True,
    )
    return int(done.stdout), done.stderr


def test_the_profile_of_2000_points_and_80_parameters_names_the_covariance_time() -> None:
    iterations, profile = _profile()
    assert iterations > 1
    ((_, n_free, n_points),) = _COVARIANCE.findall(profile)
    assert (int(n_free), int(n_points)) == (80, 2000)
    ((_, n_derived),) = _DERIVED.findall(profile)
    assert int(n_derived) == 60


if __name__ == "__main__":
    result = run_scenario()
    assert result.success, result.message
    print(result.n_iter)
