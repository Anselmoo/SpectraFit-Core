r"""How much faster is the finite-difference Jacobian on 8 threads than on one?

Ten peaks with five ties on 2000 points, 25 free parameters, are fitted with ``jacobian="finite_difference"``
on 1, 2, 4 and 8 engine threads. The engine reports the time spent in the Jacobian; the time of one is the
median over ``--repeats`` fits. Target: at least 3 times faster on 8 threads, on 8 or more physical cores.

One Jacobian is 25 evaluations of the model beside the point and one at it. That one stays on one thread, so
the best ratio on 8 threads is $26 / (1 + \lceil 25 / 8 \rceil) = 5.2$.

A run has no target, and ``met`` is ``null``, with fewer points, without 8 threads or when the process is
restricted to fewer CPUs than the machine has physical cores. The results must be the same at every
thread count; the script exits with 1 when they are not.

Run on an idle, unrestricted machine::

    python scripts/bench_fd_threads.py --json out.json
"""

from __future__ import annotations

import argparse
import os
import re
import statistics
import sys
import tempfile
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from spectrafit_core import (
    ExprEdge,
    FitGraph,
    FitOptions,
    ModelNodeSpec,
    ModelType,
    Parameter,
    _core,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmark"))
from _record import Machine, emit, machine, target_cores

_TARGET = 3.0
_TARGET_THREADS = 8
_STATED_POINTS = 2000
_STATED_REPEATS = 7
_PEAKS = 10
_LINE = re.compile(
    r"jacobian: (?P<calls>[0-9]+) calls, (?P<ms>[0-9.]+)ms total.*fd_columns=(?P<columns>[0-9]+)",
)


class Timing(BaseModel):
    """The median time of one Jacobian with this number of threads."""

    model_config = ConfigDict(extra="forbid")

    threads: int
    jacobian_seconds: float
    speedup: float


class Record(BaseModel):
    """The result of one run of this script; ``met`` is ``None`` where no target applies."""

    model_config = ConfigDict(extra="forbid")

    machine: Machine
    points: int
    columns: int
    repeats: int
    timings: list[Timing]
    equal_results: bool
    target: float | None
    met: bool | None


def _graph() -> FitGraph:
    """Ten peaks, five of them with a parameter tied to another peak."""
    nodes = []
    for k in range(_PEAKS):
        kind = ModelType.GAUSSIAN if k % 2 == 0 else ModelType.LORENTZIAN
        parameters = {
            "amplitude": Parameter(value=2.5, scale=10.0 if k == 0 else None),
            "center": Parameter(value=2.0 * k),
            "sigma": Parameter(value=0.55, max=0.55 if k == 1 else np.inf),
        }
        nodes.append(ModelNodeSpec(id=f"p{k}", model_type=kind, parameters=parameters))
    ties = (
        ("p5", "sigma", "p0.sigma"),
        ("p6", "sigma", "1.2 * p1.sigma"),
        ("p7", "amplitude", "0.5 * p2.amplitude + 0.1"),
        ("p8", "center", "p3.center + 10"),
        ("p9", "sigma", "sqrt(p4.sigma * p0.sigma)"),
    )
    edges = [ExprEdge(target_node=n, target_param=p, expression=e) for n, p, e in ties]
    return FitGraph(nodes=nodes, expr_edges=edges)


def _data(points: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    x = np.linspace(-2.0, 20.0, points)
    clean = sum(3.0 * np.exp(-0.5 * ((x - 2.0 * k - 0.05) / 0.5) ** 2) for k in range(_PEAKS))
    return x, clean + 0.05 * np.random.default_rng(1).standard_normal(points)


def _fit(
    graph: str,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    options: str,
    threads: int,
) -> tuple[float, int, str]:
    """Fit once; the seconds per Jacobian, its columns and the result."""
    sys.stderr.flush()
    kept = os.dup(2)
    with tempfile.TemporaryFile() as profile:
        os.dup2(profile.fileno(), 2)
        try:
            text = _core.fit_arrays(graph, x, y, None, [y.size], 1, options, threads=threads)
        finally:
            os.dup2(kept, 2)
            os.close(kept)
        profile.seek(0)
        found = _LINE.search(profile.read().decode())
    if found is None:
        msg = "the engine wrote no profile line with the time of the Jacobian"
        raise RuntimeError(msg)
    return 1e-3 * float(found["ms"]) / int(found["calls"]), int(found["columns"]), text


def main() -> int:
    """Time the Jacobians, compare the results and write the record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--points", type=int, default=_STATED_POINTS)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--repeats", type=int, default=_STATED_REPEATS, help="the median is kept")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    # Read by the engine at every fit.
    os.environ["SPECTRAFIT_PROFILE"] = "1"
    graph = _graph().model_dump_json()
    options = FitOptions(solver="lm", jacobian="finite_difference").model_dump_json()
    x, y = _data(args.points)

    _core.warmup()
    threads = [1, *(n for n in args.threads if n != 1)]
    seconds: dict[int, float] = {}
    texts: set[str] = set()
    columns = 0
    for count in threads:
        _fit(graph, x, y, options, count)  # builds the pool before the first timing
        runs = [_fit(graph, x, y, options, count) for _ in range(args.repeats)]
        seconds[count] = statistics.median(run[0] for run in runs)
        columns = runs[0][1]
        texts |= {run[2] for run in runs}
    info = machine()
    stated = args.points >= _STATED_POINTS and args.repeats >= _STATED_REPEATS
    applies = (
        _TARGET_THREADS in seconds
        and (target_cores(info, None, stated_size=stated) or 0) >= _TARGET_THREADS
    )
    timings = [
        Timing(threads=n, jacobian_seconds=t, speedup=seconds[1] / t) for n, t in seconds.items()
    ]
    equal = len(texts) == 1
    emit(
        Record(
            machine=info,
            points=args.points,
            columns=columns,
            repeats=args.repeats,
            timings=timings,
            equal_results=equal,
            target=_TARGET if applies else None,
            met=seconds[1] / seconds[_TARGET_THREADS] >= _TARGET if applies else None,
        ),
        args.json,
    )
    return 0 if equal else 1


if __name__ == "__main__":
    sys.exit(main())
