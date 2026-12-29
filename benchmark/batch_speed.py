"""How much faster is one native batch than a loop of single fits?

``--spectra`` three-Gaussian spectra of ``--points`` points are fitted five
ways, all with compact results where the call offers them:

* (a) the raw bindings: ``fit_arrays_batch`` against a loop of ``fit_arrays``.
  Target: at least 0.8 times the number of physical cores, on 8 or more.
* (b) the public API: ``fit_batch`` against a loop of ``fit``. Target: at
  least 2.
* a comparator: ``fit_arrays`` on a pool of Python threads, one per core.

A run has no target, and ``met`` is ``null``, with ``--threads``, with fewer
than 1000 spectra or points, or when the process is restricted to fewer CPUs
than the machine has physical cores.

Run on an idle, unrestricted machine::

    python benchmark/batch_speed.py --spectra 1000 --points 1000 --json out.json
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from _record import (
    Machine,
    best_of,
    emit,
    machine,
    peak_spectra,
    target_cores,
    three_peaks,
)
from pydantic import BaseModel, ConfigDict
from spectrafit_core import FitOptions, MeasurementData, _core, fit
from spectrafit_core.batch import fit_batch

_CORE_FRACTION = 0.8
_TARGET_CORES = 8
_PUBLIC_TARGET = 2.0
_STATED_SPECTRA = 1000
_STATED_POINTS = 1000


class Seconds(BaseModel):
    """Best wall time of each way of fitting all spectra."""

    model_config = ConfigDict(extra="forbid")

    raw_loop: float
    raw_batch: float
    raw_thread_pool: float
    public_loop: float
    public_batch: float


class Record(BaseModel):
    """The result of one run of this script; ``None`` where no target applies."""

    model_config = ConfigDict(extra="forbid")

    machine: Machine
    spectra: int
    points: int
    repeats: int
    threads: int | None
    seconds: Seconds
    raw_ratio: float
    raw_target: float | None
    raw_met: bool | None
    public_ratio: float
    public_target: float | None
    public_met: bool | None
    thread_pool_ratio: float


def main() -> None:
    """Time the calls and write the record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--spectra", type=int, default=1000)
    parser.add_argument("--points", type=int, default=1000)
    parser.add_argument("--threads", type=int, default=None, help="of the batch calls; 1 gives ~1x")
    parser.add_argument("--repeats", type=int, default=3, help="the best of this many is kept")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    graph = three_peaks()
    options = FitOptions()
    graph_json = graph.model_dump_json()
    options_json = options.model_dump_json()
    x, spectra = peak_spectra(args.spectra, args.points)
    flat_x = np.tile(x, args.spectra)
    flat_y = spectra.ravel()
    sizes = [args.points] * args.spectra
    column = x.reshape(-1, 1).tolist()
    data = [MeasurementData(x=column, y=y.tolist()) for y in spectra]
    # The pool is built on first use; keep that out of the first timing.
    _core.warmup()
    info = machine()
    cores = info.physical_cores

    def single(y: np.ndarray) -> str:
        return _core.fit_arrays(graph_json, x, y, None, [y.size], 1, options_json, threads=1)

    def raw_loop() -> None:
        for y in spectra:
            _core.fit_arrays(graph_json, x, y, None, [y.size], 1, options_json)

    def raw_batch() -> None:
        _core.fit_arrays_batch(
            graph_json,
            flat_x,
            flat_y,
            None,
            sizes,
            1,
            options_json,
            threads=args.threads,
            compact=True,
        )

    def public_loop() -> None:
        for item in data:
            fit(graph, item, options)

    with ThreadPoolExecutor(cores or info.usable_logical_cpus) as pool:
        seconds = Seconds(
            raw_loop=best_of(args.repeats, raw_loop),
            raw_batch=best_of(args.repeats, raw_batch),
            raw_thread_pool=best_of(args.repeats, lambda: list(pool.map(single, spectra))),
            public_loop=best_of(args.repeats, public_loop),
            public_batch=best_of(
                args.repeats,
                lambda: fit_batch(graph, data, options, threads=args.threads, compact=True),
            ),
        )
    raw_ratio = seconds.raw_loop / seconds.raw_batch
    public_ratio = seconds.public_loop / seconds.public_batch
    stated = args.spectra >= _STATED_SPECTRA and args.points >= _STATED_POINTS
    counted = target_cores(info, args.threads, stated_size=stated)
    raw_target = _CORE_FRACTION * counted if counted and counted >= _TARGET_CORES else None
    public_target = _PUBLIC_TARGET if counted else None
    emit(
        Record(
            machine=info,
            spectra=args.spectra,
            points=args.points,
            repeats=args.repeats,
            threads=args.threads,
            seconds=seconds,
            raw_ratio=raw_ratio,
            raw_target=raw_target,
            raw_met=None if raw_target is None else raw_ratio >= raw_target,
            public_ratio=public_ratio,
            public_target=public_target,
            public_met=None if public_target is None else public_ratio >= public_target,
            thread_pool_ratio=seconds.raw_loop / seconds.raw_thread_pool,
        ),
        args.json,
    )


if __name__ == "__main__":
    main()
