"""How much faster is the native batch deglitch than NumPy, one spectrum after another?

``--spectra`` spectra of ``--points`` points, white noise with five spikes, are
searched by ``deglitch_batch`` and by the NumPy reference of the tests
(``tests/unit/spectrafit_core/deglitch_reference.py``), in the same run.
Target: at least 10 times faster on 8 or more physical cores. The flags of
both are compared before anything is timed.

A run has no target, and ``met`` is ``null``, with ``--threads``, with fewer
than 1000 spectra or points, with fewer than 8 physical cores, inside a
virtual machine, whose cores need not be cores of the hardware, or when the
process is restricted to fewer CPUs than the machine has physical cores.

Run on an idle, unrestricted machine::

    python benchmark/deglitch_speed.py --spectra 1000 --points 1000 --json out.json
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
from _record import Machine, best_of, emit, machine, target_cores
from pydantic import BaseModel, ConfigDict
from spectrafit_core import _core
from spectrafit_core.deglitch import DeglitchSpec, deglitch_batch

_TARGET = 10.0
_TARGET_CORES = 8
_STATED_SPECTRA = 1000
_STATED_POINTS = 1000
_WINDOW = 10.0
_REFERENCE = Path(__file__).parents[1] / "tests/unit/spectrafit_core/deglitch_reference.py"


class Seconds(BaseModel):
    """Best wall time of each way of searching all spectra."""

    model_config = ConfigDict(extra="forbid")

    numpy_loop: float
    native_batch: float


class Record(BaseModel):
    """The result of one run of this script; ``None`` where no target applies."""

    model_config = ConfigDict(extra="forbid")

    machine: Machine
    virtual_machine: bool
    spectra: int
    points: int
    repeats: int
    threads: int | None
    seconds: Seconds
    ratio: float
    target: float | None
    met: bool | None


def _load_reference() -> ModuleType:
    spec = importlib.util.spec_from_file_location("deglitch_reference", _REFERENCE)
    if spec is None or spec.loader is None:
        msg = f"cannot load {_REFERENCE}"
        raise ImportError(msg)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _is_virtual() -> bool:
    """Whether Linux reports a hypervisor; ``False`` on other systems, which are not asked."""
    path = Path("/proc/cpuinfo")
    return path.is_file() and " hypervisor" in path.read_text(encoding="utf-8")


def main() -> None:
    """Time both and write the record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--spectra", type=int, default=_STATED_SPECTRA)
    parser.add_argument("--points", type=int, default=_STATED_POINTS)
    parser.add_argument("--threads", type=int, default=None, help="of the native call")
    parser.add_argument("--repeats", type=int, default=3, help="the best of this many is kept")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    reference = _load_reference()
    rng = np.random.default_rng(1)
    values = rng.standard_normal((args.spectra, args.points))
    for row in values:
        row[rng.choice(args.points, 5, replace=False)] += 20.0
    axis = np.arange(float(args.points))
    excluded = np.zeros(args.points, dtype=np.bool_)
    axes, spectra, masks = [axis] * args.spectra, list(values), [excluded] * args.spectra
    spec = DeglitchSpec(window_x=_WINDOW)

    def numpy_loop() -> list[np.ndarray]:
        return [reference.flag(axis, y, excluded, window_x=_WINDOW)[0] for y in spectra]

    def native_batch() -> list[np.ndarray | None]:
        return [r.flags for r in deglitch_batch(axes, spectra, masks, spec, threads=args.threads)]

    # The pool is built on first use; keep that out of the first timing.
    _core.warmup()
    pairs = zip(numpy_loop(), native_batch(), strict=True)
    if not all(np.array_equal(a, b) for a, b in pairs):
        msg = "the native flags differ from those of the reference"
        raise SystemExit(msg)

    info = machine()
    seconds = Seconds(
        numpy_loop=best_of(args.repeats, numpy_loop),
        native_batch=best_of(args.repeats, native_batch),
    )
    stated = args.spectra >= _STATED_SPECTRA and args.points >= _STATED_POINTS
    cores = target_cores(info, args.threads, stated_size=stated)
    virtual = _is_virtual()
    enough = cores is not None and cores >= _TARGET_CORES
    target = _TARGET if enough and not virtual else None
    ratio = seconds.numpy_loop / seconds.native_batch
    emit(
        Record(
            machine=info,
            virtual_machine=virtual,
            spectra=args.spectra,
            points=args.points,
            repeats=args.repeats,
            threads=args.threads,
            seconds=seconds,
            ratio=ratio,
            target=target,
            met=None if target is None else ratio >= target,
        ),
        args.json,
    )


if __name__ == "__main__":
    main()
