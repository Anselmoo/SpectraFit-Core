"""What does a fit cost when its rate equations are solved numerically?

A chain of first-order steps, three species with two rates and three amplitudes free, is fitted to
the same data once with ``kinetic_species``, whose populations have a closed form, and once with
``kinetic_ode``. For each the script takes the best wall time of a whole fit and the mean time of one
Jacobian in the fastest fit, as the engine measures it under ``SPECTRAFIT_PROFILE=1``.

A fit with ``kinetic_ode`` is proposed to take at most 20 times as long. The record holds the ratio and that
limit and no verdict: it says nothing unless the machine was idle.

The build needs the cargo feature ``ode``::

    maturin develop --release --features pyo3/extension-module,ode
    python benchmark/ode_speed.py --points 1000 --repeats 20 --json out.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from _record import Machine, emit, machine
from pydantic import BaseModel, ConfigDict
from spectrafit_core import (
    FitGraph,
    FitOptions,
    FitResult,
    MeasurementData,
    _core,
    evaluate,
    fit,
    kinetic_ode,
    kinetic_species,
)
from spectrafit_core.models import ModelNodeSpec

_PROPOSED_LIMIT = 20.0
_NOISE = 1e-3
_JACOBIAN = re.compile(r"jacobian: \d+ calls, [\d.]+ms total, ([\d.]+)us/call")
_TRUTH = {
    "amplitude_0": 1.0,
    "amplitude_1": 0.6,
    "amplitude_2": 0.3,
    "k_0_1": 1.5,
    "k_1_2": 0.3,
}


class Timing(BaseModel):
    """The cost of a fit with one of the two models."""

    model_config = ConfigDict(extra="forbid")

    model_type: str
    fit_seconds: float
    jacobian_seconds: float
    n_func_evals: int | None
    n_jac_evals: int | None
    success: bool


class Record(BaseModel):
    """The result of one run of this script."""

    model_config = ConfigDict(extra="forbid")

    machine: Machine
    points: int
    repeats: int
    rtol: float
    atol: float
    solver: str
    closed_form: Timing
    solved: Timing
    fit_ratio: float
    jacobian_ratio: float
    proposed_limit_of_fit_ratio: float
    largest_relative_difference_of_rates: float


def _profiled(graph: FitGraph, data: MeasurementData) -> tuple[float, float, FitResult]:
    """Fit once; the wall time, the mean time of a Jacobian and the result."""
    sys.stderr.flush()
    kept = os.dup(2)
    with tempfile.TemporaryFile() as profile:
        os.dup2(profile.fileno(), 2)
        try:
            start = time.perf_counter()
            result = fit(graph, data, FitOptions(solver="trf"))
            seconds = time.perf_counter() - start
        finally:
            os.dup2(kept, 2)
            os.close(kept)
        profile.seek(0)
        found = _JACOBIAN.search(profile.read().decode())
    if found is None:
        msg = "the engine wrote no profile line with the time of a Jacobian"
        raise RuntimeError(msg)
    return seconds, 1e-6 * float(found[1]), result


def _timing(node: ModelNodeSpec, data: MeasurementData, repeats: int) -> tuple[Timing, FitResult]:
    graph = FitGraph(nodes=[node])
    runs = [_profiled(graph, data) for _ in range(repeats)]
    seconds, jacobian, result = min(runs, key=lambda run: run[0])
    timing = Timing(
        model_type=node.model_type.value,
        fit_seconds=seconds,
        jacobian_seconds=jacobian,
        n_func_evals=result.n_func_evals,
        n_jac_evals=result.n_jac_evals,
        success=result.success,
    )
    return timing, result


def main() -> None:
    """Time the fits and write the record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--points", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()
    if json.loads(_core.capabilities()).get("ode") is not True:
        parser.error("this build lacks the cargo feature `ode`; see the head of this script")
    os.environ["SPECTRAFIT_PROFILE"] = "1"

    x = np.linspace(-1.0, 15.0, args.points)
    held = {"center": 0.0, "center_vary": False}
    truth = kinetic_species("s", **_TRUTH, **held, sigma=0.0, sigma_vary=False)
    values = {f"s.{name}": p.value for name, p in truth.parameters.items()}
    clean = evaluate(FitGraph(nodes=[truth]), values, MeasurementData(x=x, y=x))
    y = clean + _NOISE * np.random.default_rng(1).standard_normal(x.size)
    data = MeasurementData(x=x, y=y, sigma=np.full_like(x, _NOISE))

    start = {name: 1.2 * value for name, value in _TRUTH.items()}
    closed, closed_fit = _timing(
        kinetic_species("s", **start, **held, sigma=0.0, sigma_vary=False),
        data,
        args.repeats,
    )
    solved, solved_fit = _timing(kinetic_ode("s", **start, **held), data, args.repeats)
    [solve] = solved_fit.ode_solves
    rates = [
        (solved_fit.parameters[f"s.{name}"].value, closed_fit.parameters[f"s.{name}"].value)
        for name in _TRUTH
        if name.startswith("k_")
    ]
    emit(
        Record(
            machine=machine(),
            points=args.points,
            repeats=args.repeats,
            rtol=solve.rtol,
            atol=solve.atol,
            solver=solve.solver,
            closed_form=closed,
            solved=solved,
            fit_ratio=solved.fit_seconds / closed.fit_seconds,
            jacobian_ratio=solved.jacobian_seconds / closed.jacobian_seconds,
            proposed_limit_of_fit_ratio=_PROPOSED_LIMIT,
            largest_relative_difference_of_rates=max(abs(a / b - 1.0) for a, b in rates),
        ),
        args.json,
    )


if __name__ == "__main__":
    main()
