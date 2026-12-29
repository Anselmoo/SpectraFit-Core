"""Do fits on several Python threads run at the same time?

Each of ``--fits`` fits of one Gaussian runs on one engine thread; a pool of
1, 4 or 8 Python threads hands them out. The ratio ``t(1) / t(n)`` is about 1
when the engine holds the GIL during a fit. Targets: at least 2.5 with 4
threads on 4 or more physical cores, at least 5 with 8 threads on 8 or more.

A run has no target, and ``met`` is ``null``, with fewer than 200 fits or 2000
points, or when the process is restricted to fewer CPUs than the machine has
physical cores.

Run on an idle, unrestricted machine::

    python benchmark/gil_scaling.py --fits 200 --points 2000 --threads 1,4,8 --json out.json
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from _record import Machine, best_of, emit, machine, target_cores
from pydantic import BaseModel, ConfigDict
from spectrafit_core import FitOptions, _core
from spectrafit_core.compose import compose, gaussian

_TARGETS = {4: 2.5, 8: 5.0}
_STATED_FITS = 200
_STATED_POINTS = 2000


class Scaling(BaseModel):
    """Timing of one thread count; ``target`` is ``None`` where none applies."""

    model_config = ConfigDict(extra="forbid")

    threads: int
    seconds: float
    ratio: float
    target: float | None
    met: bool | None


class Record(BaseModel):
    """The result of one run of this script."""

    model_config = ConfigDict(extra="forbid")

    machine: Machine
    fits: int
    points: int
    repeats: int
    scaling: list[Scaling]


def main() -> None:
    """Time the calls and write the record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fits", type=int, default=200)
    parser.add_argument("--points", type=int, default=2000)
    parser.add_argument("--threads", default="1,4,8", help="comma-separated; 1 is the reference")
    parser.add_argument("--repeats", type=int, default=3, help="the best of this many is kept")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    graph = compose([gaussian("g", amplitude=2.0, center=0.0, sigma=1.0)]).build().model_dump_json()
    options = FitOptions().model_dump_json()
    x = np.linspace(-5.0, 5.0, args.points)
    noise = np.random.default_rng(1).standard_normal((args.fits, args.points))
    spectra = np.ascontiguousarray(3.0 * np.exp(-((x - 0.5) ** 2) / 1.28) + 0.02 * noise)

    def fit(y: np.ndarray) -> str:
        return _core.fit_arrays(graph, x, y, None, [y.size], 1, options, threads=1)

    def run(threads: int) -> float:
        with ThreadPoolExecutor(threads) as pool:
            return best_of(args.repeats, lambda: list(pool.map(fit, spectra)))

    # The pool is built on first use; keep that out of the first timing.
    _core.warmup()
    info = machine()
    stated = args.fits >= _STATED_FITS and args.points >= _STATED_POINTS
    # Each fit runs on one engine thread by design, so no thread option applies.
    cores = target_cores(info, None, stated_size=stated) or 0
    reference = run(1)
    scaling = []
    for threads in sorted({int(part) for part in args.threads.split(",")} | {1}):
        seconds = reference if threads == 1 else run(threads)
        target = _TARGETS.get(threads) if cores >= threads else None
        ratio = reference / seconds
        scaling.append(
            Scaling(
                threads=threads,
                seconds=seconds,
                ratio=ratio,
                target=target,
                met=None if target is None else ratio >= target,
            ),
        )
    emit(
        Record(
            machine=info,
            fits=args.fits,
            points=args.points,
            repeats=args.repeats,
            scaling=scaling,
        ),
        args.json,
    )


if __name__ == "__main__":
    main()
