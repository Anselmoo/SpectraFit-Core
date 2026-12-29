"""What the timing scripts of this folder share: the machine, the data, the clock.

The record names the CPU model and the core counts, never the machine. A core
count that the system does not report is ``None``.
"""

from __future__ import annotations

import os
import platform
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from spectrafit_core import FitGraph
from spectrafit_core.compose import compose, gaussian


class Machine(BaseModel):
    """The CPU a timing was taken on.

    ``physical_cores`` is what the system reports; inside a virtual machine it
    counts virtual cores, which need not be cores of the hardware.
    """

    model_config = ConfigDict(extra="forbid")

    cpu_model: str
    physical_cores: int | None
    usable_logical_cpus: int
    system: str


def _sysctl(name: str) -> str | None:
    done = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, check=False)
    return done.stdout.strip() or None


def _cpuinfo() -> tuple[str | None, int | None]:
    """Return the model name and the number of distinct cores of ``/proc/cpuinfo``."""
    path = Path("/proc/cpuinfo")
    if not path.is_file():
        return None, None
    model = None
    cores: set[tuple[str, str]] = set()
    for block in path.read_text(encoding="utf-8").split("\n\n"):
        pairs = (line.partition(":") for line in block.splitlines())
        fields = {key.strip(): value.strip() for key, _, value in pairs}
        model = model or fields.get("model name")
        if "core id" in fields:
            cores.add((fields.get("physical id", "0"), fields["core id"]))
    return model, len(cores) or None


def machine() -> Machine:
    """Describe the CPU of this process."""
    if sys.platform == "darwin":
        cores = _sysctl("hw.physicalcpu")
        model, physical = _sysctl("machdep.cpu.brand_string"), int(cores) if cores else None
    else:
        model, physical = _cpuinfo()
    affinity = getattr(os, "sched_getaffinity", None)
    return Machine(
        cpu_model=model or platform.processor() or "unknown",
        physical_cores=physical,
        usable_logical_cpus=len(affinity(0)) if affinity else os.cpu_count() or 1,
        system=platform.system(),
    )


def target_cores(
    info: Machine,
    threads: int | None,
    *,
    stated_size: bool,
    at_least: int = 1,
) -> int | None:
    """Return the physical cores a target is set from; ``None`` if the run has no target.

    A run has none when the engine threads are set by hand, when its problem is
    smaller than the one the target is stated for, when the machine has fewer than
    ``at_least`` physical cores, or when the process may use fewer CPUs than it has.
    """
    cores = info.physical_cores
    if threads is not None or not stated_size or cores is None or cores < at_least:
        return None
    return cores if info.usable_logical_cpus >= cores else None


def best_of(repeats: int, run: Callable[[], object]) -> float:
    """Return the shortest wall time of ``repeats`` calls of ``run``, in seconds."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        run()
        times.append(time.perf_counter() - start)
    return min(times)


def three_peaks() -> FitGraph:
    """Three Gaussians (nine free parameters), the graph of the batch timings."""
    return compose(
        [
            gaussian("a", amplitude=1.5, center=-2.0, sigma=0.7),
            gaussian("b", amplitude=1.5, center=0.0, sigma=0.7),
            gaussian("c", amplitude=1.5, center=2.0, sigma=0.7),
        ],
    ).build()


def peak_spectra(count: int, points: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return an axis and ``count`` noisy three-peak spectra on it, seeded."""
    x = np.linspace(-5.0, 5.0, points)
    clean = sum(
        a * np.exp(-((x - c) ** 2) / (2.0 * s**2))
        for a, c, s in ((2.0, -1.8, 0.6), (3.0, 0.2, 0.8), (1.0, 2.3, 0.5))
    )
    noise = np.random.default_rng(1).standard_normal((count, points))
    return x, np.ascontiguousarray(clean + 0.02 * noise)


def emit(record: BaseModel, path: Path | None) -> None:
    """Print the record as JSON and write it to ``path`` if given."""
    text = record.model_dump_json(indent=2) + "\n"
    sys.stdout.write(text)
    if path is not None:
        path.write_text(text, encoding="utf-8")
