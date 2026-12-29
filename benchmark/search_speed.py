"""How much faster is a generation of the global search on 8 threads than on one?

``solver="global"`` with ``de_update="generational"`` runs on a seeded three-Gaussian
spectrum (nine free parameters, 135 candidates) with 1, 2 and 8 engine threads. The engine reports the
time of its generations alone, without the first population and the refinements.
Target: at least 3 times faster on 8 threads, on 8 or more physical cores.

The draws and the comparison stay on one thread, so the ratio grows with ``--points``. By
Amdahl's law a ratio of 3 on 8 threads needs at least 76 % of the time of a generation
in the evaluations. The target is stated for 100 000 points or more.

A run has no target, and ``met`` is ``null``, with fewer than 100 000 points or 20 generations, or when the
process is restricted to fewer CPUs than the machine has physical cores.

Run on an idle, unrestricted machine::

    python benchmark/search_speed.py --points 100000 --json out.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
from _record import Machine, emit, machine, peak_spectra, target_cores, three_peaks
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from spectrafit_core import Budget, FitOptions, _core

_TARGET = 3.0
_TARGET_CORES = 8
_STATED_POINTS = 100_000
_STATED_GENERATIONS = 20
_THREADS = (1, 2, 8)
_LINE = re.compile(r"search=([0-9.]+)ms generations=([0-9]+) population=([0-9]+)")


class Timing(BaseModel):
    """The shortest time of one generation with this number of threads."""

    model_config = ConfigDict(extra="forbid")

    threads: int
    generation_seconds: float
    speedup: float


class Record(BaseModel):
    """The result of one run of this script; ``met`` is ``None`` where no target applies."""

    model_config = ConfigDict(extra="forbid")

    machine: Machine
    points: int
    generations: int
    candidates: int
    repeats: int
    timings: list[Timing]
    equal_results: bool
    target: float | None
    met: bool | None


def _search(
    graph: str,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    options: str,
    threads: int,
) -> tuple[float, int, int, str]:
    """Fit once; the seconds per generation, the generations, the candidates and the result."""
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
        msg = "the engine wrote no profile line with the time of the search"
        raise RuntimeError(msg)
    generations = int(found[2])
    return 1e-3 * float(found[1]) / generations, generations, int(found[3]), text


def main() -> None:
    """Time the searches and write the record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--points", type=int, default=_STATED_POINTS)
    parser.add_argument("--generations", type=int, default=_STATED_GENERATIONS)
    parser.add_argument("--repeats", type=int, default=3, help="the best of this many is kept")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    # Read by the engine at every fit.
    os.environ["SPECTRAFIT_PROFILE"] = "1"
    graph = three_peaks().model_dump_json()
    x, spectra = peak_spectra(1, args.points)
    options = FitOptions(
        solver="global",
        seed=42,
        de_update="generational",
        budget=Budget(max_iter=args.generations),
    ).model_dump_json()

    _core.warmup()
    seconds: dict[int, float] = {}
    results = []
    generations = candidates = 0
    for threads in _THREADS:
        runs = [_search(graph, x, spectra[0], options, threads) for _ in range(args.repeats)]
        seconds[threads] = min(run[0] for run in runs)
        _, generations, candidates, _ = runs[0]
        results += [json.loads(run[3]) for run in runs]
    timings = [
        Timing(threads=n, generation_seconds=t, speedup=seconds[1] / t) for n, t in seconds.items()
    ]
    info = machine()
    stated = args.points >= _STATED_POINTS and generations >= _STATED_GENERATIONS
    applies = (target_cores(info, None, stated_size=stated) or 0) >= _TARGET_CORES
    speedup = seconds[1] / seconds[8]
    emit(
        Record(
            machine=info,
            points=args.points,
            generations=generations,
            candidates=candidates,
            repeats=args.repeats,
            timings=timings,
            equal_results=all(result == results[0] for result in results),
            target=_TARGET if applies else None,
            met=speedup >= _TARGET if applies else None,
        ),
        args.json,
    )


if __name__ == "__main__":
    main()
