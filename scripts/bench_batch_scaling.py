r"""How does a batch of fits scale with the number of engine threads?

``--spectra`` one-Gaussian spectra of ``--points`` points are fitted with
``fit_batch`` and with the native ``fit_arrays_batch`` at every thread count of
``--threads``, passed explicitly so that ``RAYON_NUM_THREADS`` does not matter.
The speed-up is $S(t) = T(1) / T(t)$.

* native call: the target is $S(t) \geq 0.7\,t$ for every ``t`` up to the number
  of physical cores, on a machine with at least four of them.
* ``fit_batch``: recorded without a target. Python validates every result under
  the GIL, so this part does not scale.

The results must be the same at every thread count; the script exits with 1 when
they are not. A run has no target, and ``met`` is ``null``, when it is smaller
than 256 spectra of 2000 points or the process is restricted to fewer CPUs than
the machine has physical cores.

Run on an idle, unrestricted machine::

    python scripts/bench_batch_scaling.py --json out.json
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict
from spectrafit_core import FitOptions, MeasurementData, _core
from spectrafit_core.batch import fit_batch
from spectrafit_core.compose import compose, gaussian

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmark"))
from _record import Machine, best_of, emit, machine

_EFFICIENCY = 0.7
_MIN_CORES = 4
_STATED_SPECTRA = 256
_STATED_POINTS = 2000


class Step(BaseModel):
    """The timings and result digests at one thread count."""

    model_config = ConfigDict(extra="forbid")

    threads: int
    native_seconds: float
    public_seconds: float
    native_speedup: float
    public_speedup: float
    native_digest: str
    public_digest: str
    target: float | None
    met: bool | None


class Record(BaseModel):
    """The result of one run of this script."""

    model_config = ConfigDict(extra="forbid")

    machine: Machine
    spectra: int
    points: int
    repeats: int
    steps: list[Step]
    digests_equal: bool


def _digest(texts: list[str]) -> str:
    return hashlib.sha256("\n".join(texts).encode()).hexdigest()


def main() -> int:
    """Time the calls, compare the results and write the record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--spectra", type=int, default=_STATED_SPECTRA)
    parser.add_argument("--points", type=int, default=_STATED_POINTS)
    parser.add_argument(
        "--threads",
        type=int,
        nargs="+",
        default=None,
        help="thread counts; 1 is always run first. Default: 1 2 4 8 up to the physical cores",
    )
    parser.add_argument("--repeats", type=int, default=3, help="the best of this many is kept")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    info = machine()
    cores = info.physical_cores
    wanted = args.threads or [t for t in (2, 4, 8) if t <= (cores or 1)]
    threads = [1, *[t for t in wanted if t != 1]]
    graph = compose([gaussian("g", amplitude=1.0, center=0.1, sigma=1.0)]).build()
    options = FitOptions()
    graph_json, options_json = graph.model_dump_json(), options.model_dump_json()
    x = np.linspace(-5.0, 5.0, args.points)
    clean = 2.0 * np.exp(-((x - 0.3) ** 2) / (2.0 * 1.3**2))
    noise = np.random.default_rng(1).standard_normal((args.spectra, args.points))
    spectra = clean + 0.02 * noise
    flat_x, flat_y = np.tile(x, args.spectra), np.ascontiguousarray(spectra).ravel()
    sizes = [args.points] * args.spectra
    data = [MeasurementData(x=x, y=y) for y in spectra]

    stated = args.spectra >= _STATED_SPECTRA and args.points >= _STATED_POINTS
    counted = (
        cores is not None and cores >= _MIN_CORES and info.usable_logical_cpus >= cores and stated
    )
    steps: list[Step] = []
    for count in threads:
        outputs: dict[str, str] = {}

        def native(count: int = count, outputs: dict[str, str] = outputs) -> None:
            outputs["native"] = _core.fit_arrays_batch(
                graph_json,
                flat_x,
                flat_y,
                None,
                sizes,
                1,
                options_json,
                threads=count,
            )

        def public(count: int = count, outputs: dict[str, str] = outputs) -> None:
            results = fit_batch(graph, data, options, threads=count)
            outputs["public"] = _digest([result.model_dump_json() for result in results])

        native(count)  # builds the pool before the first timing
        native_seconds = best_of(args.repeats, native)
        public_seconds = best_of(args.repeats, public)
        base_native = steps[0].native_seconds if steps else native_seconds
        base_public = steps[0].public_seconds if steps else public_seconds
        speedup = base_native / native_seconds
        target = _EFFICIENCY * count if counted and 1 < count <= (cores or 0) else None
        steps.append(
            Step(
                threads=count,
                native_seconds=native_seconds,
                public_seconds=public_seconds,
                native_speedup=speedup,
                public_speedup=base_public / public_seconds,
                native_digest=_digest([outputs["native"]]),
                public_digest=outputs["public"],
                target=target,
                met=None if target is None else speedup >= target,
            ),
        )
    equal = len({step.native_digest for step in steps}) == 1
    equal = equal and len({step.public_digest for step in steps}) == 1
    emit(
        Record(
            machine=info,
            spectra=args.spectra,
            points=args.points,
            repeats=args.repeats,
            steps=steps,
            digests_equal=equal,
        ),
        args.json,
    )
    return 0 if equal else 1


if __name__ == "__main__":
    sys.exit(main())
