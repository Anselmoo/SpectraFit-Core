"""Is one native multi-start call faster than a Python loop of single fits?

``--starts`` start points of a three-Gaussian graph are fitted to one spectrum,
once by a Python loop over the single fit and once by ``fit_multistart_arrays``.
Both go to the raw bindings, so no Pydantic validation is in either timing.
Target: the native call is at least 5 times faster on 8 or more physical cores.

A run has no target, and ``met`` is ``null``, with ``--threads``, with fewer
than 256 starts or 1000 points, or when the process is restricted to fewer CPUs
than the machine has physical cores.

Run on an idle, unrestricted machine::

    python benchmark/multistart_speed.py --starts 256 --points 1000 --json out.json
"""

from __future__ import annotations

import argparse
import json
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
from spectrafit_core import FitOptions, _core

_TARGET = 5.0
_TARGET_CORES = 8
_STATED_STARTS = 256
_STATED_POINTS = 1000


class Record(BaseModel):
    """The result of one run of this script; ``met`` is ``None`` where no target applies."""

    model_config = ConfigDict(extra="forbid")

    machine: Machine
    starts: int
    points: int
    repeats: int
    threads: int | None
    python_loop_seconds: float
    native_seconds: float
    ratio: float
    target: float | None
    met: bool | None


def main() -> None:
    """Time the calls and write the record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--starts", type=int, default=256)
    parser.add_argument("--points", type=int, default=1000)
    parser.add_argument("--threads", type=int, default=None, help="of the native call; 1 gives ~1x")
    parser.add_argument("--repeats", type=int, default=3, help="the best of this many is kept")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    graph = three_peaks().model_dump_json()
    options = FitOptions().model_dump_json()
    x, spectra = peak_spectra(1, args.points)
    y = spectra[0]
    sizes = [y.size]
    free_keys = json.loads(_core.fit_arrays(graph, x, y, None, sizes, 1, options))[
        "covariance_param_order"
    ]
    base = json.loads(graph)
    nodes = {node["id"]: node["parameters"] for node in base["nodes"]}
    start_values = np.array(
        [nodes[node][name]["value"] for node, name in (key.split(".") for key in free_keys)],
    )
    jitter = np.random.default_rng(2).uniform(-0.2, 0.2, (args.starts, len(free_keys)))
    starts = np.ascontiguousarray(start_values + jitter)

    graphs = []
    for row in starts:
        for key, value in zip(free_keys, row, strict=True):
            node, name = key.split(".")
            nodes[node][name]["value"] = float(value)
        graphs.append(json.dumps(base))

    def python_loop() -> None:
        for start_graph in graphs:
            _core.fit_arrays(start_graph, x, y, None, sizes, 1, options)

    def native() -> None:
        _core.fit_multistart_arrays(
            graph,
            starts,
            x,
            y,
            None,
            sizes,
            1,
            options,
            threads=args.threads,
        )

    # The pool is built on first use; keep that out of the first timing.
    _core.warmup()
    info = machine()
    python_seconds = best_of(args.repeats, python_loop)
    native_seconds = best_of(args.repeats, native)
    ratio = python_seconds / native_seconds
    stated = args.starts >= _STATED_STARTS and args.points >= _STATED_POINTS
    applies = (target_cores(info, args.threads, stated_size=stated) or 0) >= _TARGET_CORES
    emit(
        Record(
            machine=info,
            starts=args.starts,
            points=args.points,
            repeats=args.repeats,
            threads=args.threads,
            python_loop_seconds=python_seconds,
            native_seconds=native_seconds,
            ratio=ratio,
            target=_TARGET if applies else None,
            met=ratio >= _TARGET if applies else None,
        ),
        args.json,
    )


if __name__ == "__main__":
    main()
