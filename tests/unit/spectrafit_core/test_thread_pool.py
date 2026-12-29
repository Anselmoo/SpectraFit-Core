r"""The engine's thread pool: none at import, named workers, ``threads`` per call.

Importing ``spectrafit_core`` starts no thread. A fit runs in a pool of named
workers (``spectrafit-0``, ``spectrafit-1``, ...) built on first use and sized
by ``threads``, or by the machine when ``threads`` is ``None``;
``threads=1`` runs on the calling thread and starts no worker at all.
``warmup()`` builds the default pool ahead of the first fit.

The thread counts are read from ``/proc/self/task``, so those tests run on
Linux only. Each runs in a fresh interpreter: pools are cached for the life of
a process, so a pool built by an earlier test would hide the one under test.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import textwrap
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from spectrafit_core import FitGraph, FitOptions, MeasurementData, _core, fit, fit_fast
from spectrafit_core.batch import fit_batch
from spectrafit_core.compose import compose, gaussian
from spectrafit_core.deglitch import DeglitchSpec, deglitch_batch
from spectrafit_core.exceptions import ParseError, SpecificationError
from spectrafit_core.fit import _phase_check_threads
from spectrafit_core.multistart import fit_multistart

ROOT = Path(__file__).resolve().parents[3]
PYI = ROOT / "python" / "spectrafit_core" / "_core.pyi"
AUDIT_NOTES = ROOT / "scripts" / "binding_audit_notes.toml"

linux_only = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="reads thread counts and names from /proc/self/task",
)

_PRELUDE = textwrap.dedent(
    r"""
    import os, re, threading
    import numpy as np
    import pydantic  # noqa: F401  (its import-time threads belong to the baseline)

    def n_tasks():
        return len(os.listdir("/proc/self/task"))

    def status_threads():
        with open("/proc/self/status") as fh:
            return int(re.search(r"^Threads:\s+(\d+)$", fh.read(), re.MULTILINE)[1])

    def comms():
        names = []
        for tid in os.listdir("/proc/self/task"):
            try:
                with open(f"/proc/self/task/{tid}/comm") as fh:
                    names.append(fh.read().strip())
            except OSError:
                pass  # the task ended between listdir and open
        return names

    class Watcher(threading.Thread):
        def __init__(self):
            super().__init__(daemon=True)
            self.stop = threading.Event()
            self.max_tasks = 0
            self.names = set()

        def run(self):
            while not self.stop.is_set():
                self.max_tasks = max(self.max_tasks, n_tasks())
                self.names.update(comms())

    def gaussian2d_problem(n_side=600):
        from spectrafit_core import FitGraph, MeasurementData, ModelNodeSpec, ModelType, Parameter
        g = np.linspace(-3.0, 3.0, n_side)
        xx, yy = np.meshgrid(g, g, indexing="ij")
        x = np.column_stack([xx.ravel(), yy.ravel()])
        y = 2.5 * np.exp(-((x[:, 0] - 0.4) ** 2) / (2 * 0.9**2) - ((x[:, 1] + 0.7) ** 2) / (2 * 1.2**2))
        y = y + 0.01 * np.random.default_rng(7).standard_normal(y.size)
        start = {"amplitude": 2.0, "center_x": 0.3, "center_y": -0.6, "sigma_x": 0.8, "sigma_y": 1.1}
        graph = FitGraph(nodes=[ModelNodeSpec(
            id="g2", model_type=ModelType.GAUSSIAN2D,
            parameters={k: Parameter(value=v, min=1e-3 if k.startswith("sigma") else None)
                        for k, v in start.items()},
        )])
        return graph, MeasurementData(x=x, y=y)
    """,
)


def _run_script(body: str) -> dict[str, Any]:
    """Run ``_PRELUDE`` + ``body`` in a fresh interpreter; return its JSON line.

    BLAS and OpenMP pools are pinned to one thread so they cannot add threads
    of their own; ``RAYON_NUM_THREADS`` is dropped so ``threads=None`` sizes
    the pool from the machine.
    """
    env = {k: v for k, v in os.environ.items() if k != "RAYON_NUM_THREADS"}
    env |= {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    proc = subprocess.run(
        [sys.executable, "-c", _PRELUDE + textwrap.dedent(body)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


@linux_only
def test_import_starts_no_thread_and_the_default_pool_is_capped() -> None:
    """Import adds no task; ``threads=None`` fits add at most ``os.cpu_count()``."""
    out = _run_script(
        """
        import json
        before = n_tasks()
        import spectrafit_core
        import spectrafit_core._core
        after_import = n_tasks()
        graph, data = gaussian2d_problem(60)
        spectrafit_core.fit(graph, data, threads=None)
        after_first = n_tasks()
        spectrafit_core.fit(graph, data, threads=None)
        after_second = n_tasks()
        print(json.dumps({"before": before, "after_import": after_import,
                          "after_first": after_first, "after_second": after_second,
                          "cpus": os.cpu_count()}))
        """,
    )
    assert out["after_import"] - out["before"] == 0
    assert out["after_first"] - out["before"] <= out["cpus"]
    assert out["after_second"] == out["after_first"]


@linux_only
def test_the_thread_count_of_the_process_is_not_raised_by_import_or_one_thread() -> None:
    """``Threads`` in ``/proc/self/status`` is the same before and after the import.

    A ``threads=1`` fit leaves it unchanged, during the fit (sampled from a thread
    that runs before the count is taken) and after it.
    """
    out = _run_script(
        """
        import json
        before_import = status_threads()
        import spectrafit_core
        after_import = status_threads()
        graph, data = gaussian2d_problem(600)
        samples, stop = [], threading.Event()

        def sample():
            while not stop.is_set():
                samples.append(status_threads())

        sampler = threading.Thread(target=sample, daemon=True)
        sampler.start()
        base = status_threads()
        first = len(samples)
        spectrafit_core.fit(graph, data, threads=1)
        during = samples[first:]
        after_fit = status_threads()
        stop.set()
        sampler.join()
        print(json.dumps({"before_import": before_import, "after_import": after_import,
                          "base": base, "during": sorted(set(during)),
                          "n_during": len(during), "after_fit": after_fit}))
        """,
    )
    assert out["after_import"] == out["before_import"]
    assert out["n_during"] > 0
    assert out["during"] == [out["base"]]
    assert out["after_fit"] == out["base"]


@linux_only
def test_one_thread_fit_runs_on_the_caller() -> None:
    """``threads=1`` on 360 000 points starts no ``spectrafit-*`` worker."""
    out = _run_script(
        """
        import json
        import spectrafit_core
        graph, data = gaussian2d_problem(600)
        base = n_tasks()
        w = Watcher()
        w.start()
        spectrafit_core.fit(graph, data, threads=1)
        w.stop.set()
        w.join()
        print(json.dumps({"base": base, "max": w.max_tasks,
                          "workers": sorted(n for n in w.names if n.startswith("spectrafit-"))}))
        """,
    )
    assert out["workers"] == []
    assert out["max"] <= out["base"] + 1  # + the watcher thread itself


@linux_only
def test_one_thread_batch_multistart_and_global_start_no_worker() -> None:
    """``threads=1`` runs batch, multi-start and global fits on the caller too."""
    out = _run_script(
        """
        import json
        from spectrafit_core import FitOptions, MeasurementData
        from spectrafit_core.batch import fit_batch
        from spectrafit_core.compose import compose, gaussian
        from spectrafit_core.multistart import fit_multistart
        graph = compose([gaussian("g", amplitude=1.0, center=0.2, sigma=1.0)]).build()
        x = np.linspace(-5.0, 5.0, 400)
        data = MeasurementData(x=x, y=2.0 * np.exp(-((x - 0.3) ** 2) / 2.0))
        base = n_tasks()
        w = Watcher()
        w.start()
        fit_batch(graph, [data, data, data], threads=1)
        fit_multistart(graph, np.array([[1.0, 0.0, 1.0], [2.0, 0.5, 0.8]]), data, threads=1)
        import spectrafit_core
        spectrafit_core.fit(graph, data, FitOptions(solver="global", seed=3), threads=1)
        w.stop.set()
        w.join()
        print(json.dumps({"base": base, "max": w.max_tasks,
                          "workers": sorted(n for n in w.names if n.startswith("spectrafit-"))}))
        """,
    )
    assert out["workers"] == []
    assert out["max"] <= out["base"] + 1


@linux_only
def test_four_threads_run_on_four_named_workers() -> None:
    """``threads=4`` shows four ``spectrafit-<n>`` threads, each name <= 15 chars."""
    out = _run_script(
        """
        import json
        import spectrafit_core
        graph, data = gaussian2d_problem(600)
        w = Watcher()
        w.start()
        spectrafit_core.fit(graph, data, threads=4)
        w.stop.set()
        w.join()
        print(json.dumps({"names": sorted(w.names)}))
        """,
    )
    workers = [n for n in out["names"] if n.startswith("spectrafit-")]
    assert len([n for n in workers if re.fullmatch(r"spectrafit-[0-9]+", n)]) >= 4
    assert all(len(n) <= 15 for n in workers)


def test_warmup_reports_the_default_pool_size() -> None:
    """``warmup()`` returns ``{"threads": n}`` with ``n >= 1``."""
    out = json.loads(_core.warmup())
    assert set(out) == {"threads"}
    assert isinstance(out["threads"], int)
    assert out["threads"] >= 1


def test_warmup_is_stubbed_and_audited() -> None:
    """``warmup`` has a stub in ``_core.pyi`` and a binding-audit note."""
    if not PYI.is_file() or not AUDIT_NOTES.is_file():
        pytest.skip("source tree not available")
    assert "def warmup(" in PYI.read_text(encoding="utf-8")
    notes = tomllib.loads(AUDIT_NOTES.read_text(encoding="utf-8"))
    assert "warmup" in notes["pyfunctions"]


def _small() -> tuple[FitGraph, MeasurementData]:
    graph = compose([gaussian("g", amplitude=1.0, center=0.2, sigma=1.0)]).build()
    x = np.linspace(-5.0, 5.0, 200)
    return graph, MeasurementData(x=x, y=2.0 * np.exp(-((x - 0.3) ** 2) / 2.0))


@pytest.mark.parametrize("threads", [0, -1])
def test_fit_rejects_fewer_than_one_thread(threads: int) -> None:
    """``fit(..., threads=0)`` raises ``SpecificationError`` naming ``threads``."""
    graph, data = _small()
    with pytest.raises(SpecificationError, match="threads") as info:
        fit(graph, data, threads=threads)
    assert info.value.kind == "invalid_option"


def test_fit_batch_rejects_zero_threads() -> None:
    """``fit_batch(..., threads=0)`` raises ``SpecificationError`` naming ``threads``."""
    graph, data = _small()
    with pytest.raises(SpecificationError, match="threads"):
        fit_batch(graph, [data], threads=0)


@pytest.mark.parametrize("entry", ["fit_arrays", "fit_arrays_numpy"])
def test_core_array_fits_reject_zero_threads(entry: str) -> None:
    """The ``_core`` array fits reject ``threads=0`` as ``invalid_option``."""
    graph, data = _small()
    x = np.asarray(data.x, dtype=np.float64).ravel()
    y = np.asarray(data.y, dtype=np.float64)
    with pytest.raises(SpecificationError, match="threads") as info:
        getattr(_core, entry)(
            graph.model_dump_json(),
            x,
            y,
            None,
            [y.size],
            1,
            FitOptions().model_dump_json(),
            threads=0,
        )
    assert info.value.kind == "invalid_option"


@pytest.mark.parametrize("threads", [1025, 2**70])
def test_every_function_rejects_more_threads_than_the_limit(threads: int) -> None:
    """More than 1024 threads are refused as ``SpecificationError``, before any work."""
    graph, data = _small()
    axis = np.asarray(data.x, dtype=np.float64).ravel()
    calls = {
        "fit": lambda: fit(graph, data, threads=threads),
        "fit_fast": lambda: fit_fast(graph, data, threads=threads),
        "fit_batch": lambda: fit_batch(graph, [data], threads=threads),
        "fit_multistart": lambda: fit_multistart(
            graph,
            np.array([[1.0, 0.2, 1.0]]),
            data,
            threads=threads,
        ),
        "deglitch_batch": lambda: deglitch_batch(
            [axis],
            [data.y],
            None,
            DeglitchSpec(window_x=1.0),
            threads=threads,
        ),
    }
    for name, call in calls.items():
        with pytest.raises(SpecificationError) as info:
            call()
        assert (info.value.kind, str(info.value)) == (
            "invalid_option",
            f"threads must be <= 1024, got {threads}",
        ), name


def test_the_python_check_accepts_1024_threads() -> None:
    """The limit itself passes. Only the check is called, since a fit would start the threads."""
    _phase_check_threads(1024)


_AXIS = np.linspace(0.0, 1.0, 4)
_FIT = ("{", _AXIS, _AXIS, None, [4], 1, "{}")


@pytest.mark.parametrize(
    ("entry", "arguments"),
    [
        ("fit_arrays", _FIT),
        ("fit_arrays_numpy", _FIT),
        ("fit_arrays_batch", _FIT),
        ("fit_multistart_arrays", ("{", np.ones((1, 1)), *_FIT[1:])),
        ("deglitch_batch", ([_AXIS], [_AXIS], None, "{")),
    ],
)
def test_the_engine_accepts_1024_threads_and_no_more(entry: str, arguments: tuple) -> None:
    """The engine checks ``threads`` before it reads the JSON, and 1024 passes the check."""

    def call(threads: int) -> None:
        getattr(_core, entry)(*arguments, threads=threads)

    with pytest.raises(SpecificationError) as info:
        call(1025)
    assert (info.value.kind, str(info.value)) == (
        "invalid_option",
        "threads must be <= 1024, got 1025",
    )
    with pytest.raises(ParseError):
        call(1024)


def test_the_environment_variable_has_the_same_limit() -> None:
    """``RAYON_NUM_THREADS`` above 1024 is refused by its name, and an explicit count still works."""
    code = """
        import numpy as np
        from spectrafit_core import MeasurementData, _core, fit
        from spectrafit_core.compose import compose, gaussian
        from spectrafit_core.exceptions import SpecError
        graph = compose([gaussian("g", amplitude=1.0, center=0.2, sigma=1.0)]).build()
        x = np.linspace(-5.0, 5.0, 200)
        data = MeasurementData(x=x, y=2.0 * np.exp(-((x - 0.3) ** 2) / 2.0))
        for call in (lambda: fit(graph, data), _core.warmup):
            try:
                call()
            except SpecError as error:
                print(error.kind, error)
        print(fit(graph, data, threads=1).success)
    """
    done = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        env={**os.environ, "RAYON_NUM_THREADS": "1025"},
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    refused = "invalid_option RAYON_NUM_THREADS must be <= 1024, got 1025"
    assert done.stdout.splitlines() == [refused, refused, "True"]


@pytest.mark.parametrize("threads", [None, 1, 3])
def test_fit_result_does_not_depend_on_threads(threads: int | None) -> None:
    """A small fit gives the same result at any ``threads``."""
    graph, data = _small()
    expected = fit(graph, data).model_dump_json()
    assert fit(graph, data, threads=threads).model_dump_json() == expected
