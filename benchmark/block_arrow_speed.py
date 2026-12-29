r"""What does a joint fit of many datasets cost beside as many independent fits?

``--datasets`` spectra of ``--points`` points share ten parameters, and each has five of its own. They are
fitted once together with ``jacobian_mode="block_arrow"``, and once each for itself with all 15
parameters in one ``fit_batch``. Target: the joint fit takes less than twice the time of the
independent ones, for 200 datasets of 1000 points on 8 or more physical cores.

Both times are those of the engine, which reports them itself: without the reading of the request and the
writing of the result, whose covariance alone is 1010 x 1010 numbers in the joint fit. The time is the median of
``--repeats``. ``solve_seconds`` and ``errors_seconds`` split the joint fit into the solver and the standard errors.

A run has no target, and ``met`` is ``null``, with a smaller problem, fewer repeats, with ``--threads``, on fewer
than 8 physical cores, or when the process is restricted to fewer CPUs than the machine has physical
cores. The script exits with 1 when a fit does not converge.

Run on an idle, unrestricted machine::

    python benchmark/block_arrow_speed.py --json out.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from _record import Machine, emit, machine, target_cores
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from spectrafit_core import FitGraph, FitOptions, ModelNodeSpec, Parameter, _core
from spectrafit_core.compose import gaussian, linear

_TARGET = 2.0
_TARGET_CORES = 8
_STATED_DATASETS = 200
_STATED_POINTS = 1000
_STATED_REPEATS = 5
_SHARED = ((3.0, -6.0, 0.6), (2.0, 5.5, 0.8), (2.5, 1.5, 0.5))
_FOURTH = (1.2, -8.0, 0.4)

type Array = NDArray[np.float64]


class Record(BaseModel):
    """The result of one run of this script; ``met`` is ``None`` where no target applies."""

    model_config = ConfigDict(extra="forbid")

    machine: Machine
    datasets: int
    points: int
    parameters: int
    repeats: int
    threads: int | None
    joint_seconds: float
    solve_seconds: float
    errors_seconds: float
    independent_seconds: float
    ratio: float
    all_converged: bool
    target: float | None
    met: bool | None


def _peak(x: Array, a: float, c: float, s: float) -> Array:
    return np.asarray(a * np.exp(-0.5 * ((x - c) / s) ** 2))


def _own(d: int) -> tuple[tuple[float, float, float], float, float]:
    peak = (1.5 + 0.5 * np.sin(0.9 * d), -2.0 + 0.4 * np.cos(0.5 * d), 0.7)
    return peak, 0.02 + 0.01 * np.sin(d), 1.0 + 0.3 * np.cos(1.3 * d)


def _common_nodes() -> list[ModelNodeSpec]:
    """Three free peaks, and one of which only the height is free."""
    nodes = [
        gaussian(f"all{k}", amplitude=1.04 * a, center=c + 0.03, sigma=1.04 * s)
        for k, (a, c, s) in enumerate(_SHARED)
    ]
    height, center, width = _FOURTH
    fourth = gaussian("fourth", amplitude=1.04 * height, center=center, sigma=width)
    held = {
        name: Parameter(value=v, vary=False) for name, v in (("center", center), ("sigma", width))
    }
    nodes.append(fourth.model_copy(update={"parameters": fourth.parameters | held}))
    return nodes


def _own_nodes(name: str, dataset: int | None) -> list[ModelNodeSpec]:
    peak = gaussian(f"own{name}", amplitude=1.5, center=-1.95, sigma=0.73)
    line = linear(f"line{name}", slope=0.015, intercept=0.9)
    return [node.model_copy(update={"dataset_index": dataset}) for node in (peak, line)]


def _data(datasets: int, points: int) -> tuple[Array, Array]:
    x = np.linspace(-10.0, 10.0, points)
    common = sum(_peak(x, *p) for p in (*_SHARED, _FOURTH))
    noise = 0.02 * np.random.default_rng(29).standard_normal((datasets, points))
    rows = []
    for d in range(datasets):
        own, slope, intercept = _own(d)
        rows.append(common + _peak(x, *own) + slope * x + intercept)
    return np.tile(x, datasets), (np.array(rows) + noise).ravel()


def _profiled[T](call: Callable[[], T]) -> tuple[T, str]:
    """Run ``call`` and return what it returns and what the engine writes to stderr."""
    sys.stderr.flush()
    kept = os.dup(2)
    with tempfile.TemporaryFile() as profile:
        os.dup2(profile.fileno(), 2)
        try:
            result = call()
        finally:
            os.dup2(kept, 2)
            os.close(kept)
        profile.seek(0)
        return result, profile.read().decode()


def _seconds(profile: str, pattern: str) -> float:
    found = re.findall(pattern, profile)
    if not found:
        msg = "the engine wrote no profile line with its time"
        raise RuntimeError(msg)
    return 1e-3 * sum(map(float, found))


def main() -> int:
    """Time both ways and write the record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", type=int, default=_STATED_DATASETS)
    parser.add_argument("--points", type=int, default=_STATED_POINTS)
    parser.add_argument("--threads", type=int, default=None, help="of the engine")
    parser.add_argument("--repeats", type=int, default=_STATED_REPEATS, help="the median is kept")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()
    if args.datasets < 2:
        parser.error("--datasets must be at least 2")

    # Read by the engine at every fit.
    os.environ["SPECTRAFIT_PROFILE"] = "1"
    x, y = _data(args.datasets, args.points)
    sizes = [args.points] * args.datasets
    scoped = [n for d in range(args.datasets) for n in _own_nodes(str(d), d)]
    joint = FitGraph(nodes=[*_common_nodes(), *scoped]).model_dump_json()
    single = FitGraph(nodes=[*_common_nodes(), *_own_nodes("", None)]).model_dump_json()
    blocks = FitOptions(solver="lm", jacobian_mode="block_arrow").model_dump_json()
    plain = FitOptions(solver="lm").model_dump_json()

    def joint_fit() -> dict[str, Any]:
        text, _ = _core.fit_arrays_numpy(joint, x, y, None, sizes, 1, blocks, threads=args.threads)
        return json.loads(text)

    def independent_fits() -> list[dict[str, Any]]:
        text = _core.fit_arrays_batch(
            single,
            x,
            y,
            None,
            sizes,
            1,
            plain,
            threads=args.threads,
            compact=True,
        )
        return json.loads(text)

    _core.warmup()
    together: list[tuple[float, float, float]] = []
    apart: list[float] = []
    converged = True
    parameters = 0
    for _ in range(args.repeats):
        result, profile = _profiled(joint_fit)
        converged &= result["success"]
        parameters = len(result["covariance_param_order"])
        whole = _seconds(profile, r"engine=([0-9.]+)ms fits=1\n")
        solve = _seconds(profile, r" solve=([0-9.]+)ms")
        errors = _seconds(profile, r" cov=([0-9.]+)ms")
        together.append((whole, solve, errors))
        items, profile = _profiled(independent_fits)
        converged &= all(item.get("result", {}).get("success", False) for item in items)
        apart.append(_seconds(profile, rf"engine=([0-9.]+)ms fits={args.datasets}\n"))
    whole, solve, errors = (statistics.median(column) for column in zip(*together, strict=True))
    independent = statistics.median(apart)

    info = machine()
    stated = (
        args.datasets >= _STATED_DATASETS
        and args.points >= _STATED_POINTS
        and args.repeats >= _STATED_REPEATS
    )
    cores = target_cores(info, args.threads, stated_size=stated, at_least=_TARGET_CORES)
    applies = cores is not None
    ratio = whole / independent
    emit(
        Record(
            machine=info,
            datasets=args.datasets,
            points=args.points,
            parameters=parameters,
            repeats=args.repeats,
            threads=args.threads,
            joint_seconds=whole,
            solve_seconds=solve,
            errors_seconds=errors,
            independent_seconds=independent,
            ratio=ratio,
            all_converged=converged,
            target=_TARGET if applies else None,
            met=ratio < _TARGET if applies else None,
        ),
        args.json,
    )
    return 0 if converged else 1


if __name__ == "__main__":
    sys.exit(main())
