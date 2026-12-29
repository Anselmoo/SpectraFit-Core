r"""How much faster, and in how much less memory, is a fit that never holds the whole Jacobian?

One spectrum of ``--n`` points is fitted with ``--p`` free parameters, once with
``jacobian_mode="dense"`` and once with ``"chunked"``. Each runs in a process of its own, so that its
peak memory is not hidden behind that of the other. The time is that of ``fit_fast``, the best of
``--repeats``. Target: chunked at least 3 times faster, on 8 or more physical cores.

The peak is that of the whole process: Python, the data and the fit. ``resident_before`` is what the
process held before the fit.

A run has no target, and ``met`` is ``null``, with fewer than a million points or 20 parameters, with
``--threads``, or when the process is restricted to fewer CPUs than the machine has physical cores. Both
fits have to give the same values to $10^{-8}$; the script exits with 1 when they do not.

Run on an idle, unrestricted machine::

    python benchmark/chunked_speed.py --n 1000000 --p 20 --json out.json
"""

from __future__ import annotations

import argparse
import multiprocessing
import resource
import sys
from pathlib import Path
from typing import Literal

import numpy as np
from _record import Machine, best_of, emit, machine, target_cores
from pydantic import BaseModel, ConfigDict
from spectrafit_core import FitGraph, FitOptions, MeasurementData, _core, fit_fast
from spectrafit_core.compose import constant, gaussian, linear

_TARGET = 3.0
_TARGET_CORES = 8
_STATED_POINTS = 1_000_000
_STATED_PARAMETERS = 20
_MAX_PARAMETERS = 40
_RTOL = 1e-8

type Mode = Literal["dense", "chunked"]


class Side(BaseModel):
    """One way of fitting, in its own process."""

    model_config = ConfigDict(extra="forbid")

    seconds: float
    peak_rss_bytes: int
    resident_before_bytes: int
    success: bool
    n_iter: int


class Record(BaseModel):
    """The result of one run of this script; ``met`` is ``None`` where no target applies."""

    model_config = ConfigDict(extra="forbid")

    machine: Machine
    points: int
    parameters: int
    repeats: int
    threads: int | None
    dense: Side
    chunked: Side
    ratio: float
    largest_relative_difference: float
    target: float | None
    met: bool | None


def _peak(k: int) -> tuple[float, float, float]:
    return 2.0 + 0.1 * k, 1.0 + 1.5 * k, 0.3 + 0.01 * k


def _problem(points: int, parameters: int) -> tuple[FitGraph, MeasurementData]:
    """Gaussians of three parameters each, and a constant or a line for what is left."""
    peaks = [_peak(k) for k in range(parameters // 3)]
    nodes = [
        gaussian(f"g{k}", amplitude=1.05 * a, center=c + 0.02, sigma=1.05 * s)
        for k, (a, c, s) in enumerate(peaks)
    ]
    match parameters % 3:
        case 1:
            nodes.append(constant("base", c=0.0))
        case 2:
            nodes.append(linear("base", slope=0.0, intercept=0.0))
        case _:
            pass
    x = np.linspace(0.0, 1.0 + 1.5 * max(len(peaks), 1), points)
    y = 0.05 * np.random.default_rng(11).standard_normal(points)
    for a, c, s in peaks:
        y += a * np.exp(-0.5 * ((x - c) / s) ** 2)
    return FitGraph(nodes=nodes), MeasurementData(x=x, y=y)


def _memory() -> tuple[int, int]:
    """Return the bytes this process holds now and held at most."""
    status = Path("/proc/self/status")
    if status.is_file():
        # Not ru_maxrss, which on Linux starts with the peak of the parent process.
        fields = dict(line.split(":", 1) for line in status.read_text().splitlines())
        now, peak = (1024 * int(fields[name].split()[0]) for name in ("VmRSS", "VmHWM"))
        return now, peak
    unit = 1 if sys.platform == "darwin" else 1024
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit
    return peak, peak


def _run(
    mode: Mode,
    points: int,
    parameters: int,
    repeats: int,
    threads: int | None,
) -> tuple[Side, dict[str, float]]:
    """Fit in this process; the timing and the values of the last fit."""
    graph, data = _problem(points, parameters)
    options = FitOptions(solver="lm", jacobian_mode=mode)
    # The pool is built on first use; keep that out of the timing.
    _core.warmup()
    before, _ = _memory()
    results = []

    def once() -> None:
        results[:] = [fit_fast(graph, data, options, threads=threads)[0]]

    seconds = best_of(repeats, once)
    result = results[0]
    side = Side(
        seconds=seconds,
        peak_rss_bytes=_memory()[1],
        resident_before_bytes=before,
        success=result.success,
        n_iter=result.n_iter,
    )
    return side, {key: p.value for key, p in result.parameters.items()}


def main() -> int:
    """Time both fits, compare their values and write the record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=_STATED_POINTS, help="points")
    parser.add_argument("--p", type=int, default=_STATED_PARAMETERS, help="free parameters")
    parser.add_argument("--threads", type=int, default=None, help="of the engine")
    parser.add_argument("--repeats", type=int, default=3, help="the best of this many is kept")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()
    if not 1 <= args.p <= _MAX_PARAMETERS:
        parser.error(f"--p must be between 1 and {_MAX_PARAMETERS}")

    fresh = multiprocessing.get_context("spawn")

    def run(mode: Mode) -> tuple[Side, dict[str, float]]:
        with fresh.Pool(1) as pool:
            return pool.apply(_run, (mode, args.n, args.p, args.repeats, args.threads))

    dense, wanted = run("dense")
    chunked, values = run("chunked")
    differences = [
        abs(values[key] - want) / max(abs(want), sys.float_info.min) if values[key] != want else 0.0
        for key, want in wanted.items()
    ]
    info = machine()
    stated = args.n >= _STATED_POINTS and args.p >= _STATED_PARAMETERS
    cores = target_cores(info, args.threads, stated_size=stated, at_least=_TARGET_CORES)
    target = None if cores is None else _TARGET
    ratio = dense.seconds / chunked.seconds
    emit(
        Record(
            machine=info,
            points=args.n,
            parameters=args.p,
            repeats=args.repeats,
            threads=args.threads,
            dense=dense,
            chunked=chunked,
            ratio=ratio,
            largest_relative_difference=max(differences),
            target=target,
            met=None if target is None else ratio >= target,
        ),
        args.json,
    )
    return 0 if max(differences) <= _RTOL else 1


if __name__ == "__main__":
    sys.exit(main())
