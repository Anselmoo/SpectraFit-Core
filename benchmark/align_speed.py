"""How does the alignment of many scans to one reference scale with the threads?

``--scans`` scans of ``--points`` points are aligned with 1, 2 and 4 threads, up to ``--threads``.
``S(t)`` is the time with one thread over the time with ``t``. Two calls are timed:

* the engine: ``fit_arrays_batch`` with ``align`` on prepared arrays.
* the public API: ``align_batch``, which also checks the input and builds the results in
  Python on one thread.

Target: ``S(4)`` of the engine is at least 0.7 times 4, for 1000 scans of 1000 points on a
machine with 4 or more physical cores. A run without these has no target, and ``met`` is ``null``.

Run on an idle, unrestricted machine::

    python benchmark/align_speed.py --scans 1000 --points 1000 --json out.json
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from _record import Machine, best_of, emit, machine, target_cores
from pydantic import BaseModel, ConfigDict
from spectrafit_core import FitOptions, MeasurementData, ReferenceTable, _core
from spectrafit_core.align import NODE, AlignModel, align_batch

_EFFICIENCY = 0.7
_TARGET_THREADS = 4
_STATED_SCANS = 1000
_STATED_POINTS = 1000
_MARGIN = 20


class Timing(BaseModel):
    """Best wall times with a number of threads and their ratio to those with one."""

    model_config = ConfigDict(extra="forbid")

    threads: int
    engine_seconds: float
    engine_speedup: float
    public_seconds: float
    public_speedup: float


class Record(BaseModel):
    """The result of one run of this script; ``met`` is ``None`` where no target applies."""

    model_config = ConfigDict(extra="forbid")

    machine: Machine
    scans: int
    points: int
    repeats: int
    timings: list[Timing]
    target: float | None
    met: bool | None


def _signal(x: np.ndarray) -> np.ndarray:
    peaks = ((0.25, 0.012, 1.0), (0.31, 0.018, 0.55), (0.62, 0.028, 0.35))
    return sum(h * np.exp(-0.5 * ((x - c) / w) ** 2) for c, w, h in peaks)


def main() -> None:
    """Time the calls and write the record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scans", type=int, default=1000)
    parser.add_argument("--points", type=int, default=1000)
    parser.add_argument("--threads", type=int, default=4, help="the largest number of threads")
    parser.add_argument("--repeats", type=int, default=5, help="the best of this many is kept")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    rng = np.random.default_rng(1)
    step = 1.0 / args.points
    grid = step * np.arange(-_MARGIN, args.points + _MARGIN)
    x = grid[_MARGIN:-_MARGIN]
    table = ReferenceTable(x=grid.tolist(), y=_signal(grid).tolist())
    shifts = step * rng.uniform(-3.0, 3.0, args.scans)
    scans = np.stack([_signal(x - s) for s in shifts]) + rng.normal(0, 0.02, (args.scans, x.size))
    data = [MeasurementData(x=x, y=y) for y in scans]
    graph_json = AlignModel().graph(table).model_dump_json()
    options_json = FitOptions(tolerance=1e-12).model_dump_json()
    flat_x, flat_y = np.tile(x, args.scans), scans.ravel()

    def engine(threads: int) -> None:
        _core.fit_arrays_batch(
            graph_json,
            flat_x,
            flat_y,
            None,
            [args.points] * args.scans,
            1,
            options_json,
            threads=threads,
            compact=True,
            align=NODE,
        )

    def public(threads: int) -> None:
        align_batch(data, table, threads=threads, compact=True)

    timings: list[Timing] = []
    threads = 1
    while threads <= args.threads:
        seconds = [
            best_of(args.repeats, lambda t=threads: engine(t)),
            best_of(args.repeats, lambda t=threads: public(t)),
        ]
        first = timings[0] if timings else None
        timings.append(
            Timing(
                threads=threads,
                engine_seconds=seconds[0],
                engine_speedup=first.engine_seconds / seconds[0] if first else 1.0,
                public_seconds=seconds[1],
                public_speedup=first.public_seconds / seconds[1] if first else 1.0,
            ),
        )
        threads *= 2

    info = machine()
    stated = args.scans >= _STATED_SCANS and args.points >= _STATED_POINTS
    cores = target_cores(info, None, stated_size=stated)
    measured = next((t for t in timings if t.threads == _TARGET_THREADS), None)
    target = None
    if measured is not None and cores is not None and cores >= _TARGET_THREADS:
        target = _EFFICIENCY * _TARGET_THREADS
    emit(
        Record(
            machine=info,
            scans=args.scans,
            points=args.points,
            repeats=args.repeats,
            timings=timings,
            target=target,
            met=None if target is None or measured is None else measured.engine_speedup >= target,
        ),
        args.json,
    )


if __name__ == "__main__":
    main()
