"""Core calls in a process forked after a core call.

``fork`` copies the memory of the process and only the thread that calls it. The
worker pools and the locks of the engine are copied too, but not the workers, nor
a thread that holds one of the locks. A child that used either would wait for ever
and without a message, so the engine gives the child pools and caches of its own
(``crates/spectrafit-core/src/fork.rs``).

Every script runs in a fresh interpreter and kills a child after a time limit, so a
hang is a failed test and not a stuck one.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[3]
LIB_RS = ROOT / "crates" / "spectrafit-core" / "src" / "lib.rs"

pytestmark = pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")

# Seconds a child may take; it needs a few milliseconds.
_LIMIT = 20

_PRELUDE = textwrap.dedent(
    """
    import json, os, select, signal, time, warnings
    warnings.simplefilter("ignore", DeprecationWarning)  # Python's own on a fork with threads
    import numpy as np
    from spectrafit_core import FitOptions, MeasurementData, _core
    from spectrafit_core.compose import compose, gaussian

    def problem(n_peaks=1, tag="g"):
        peaks = [gaussian(f"{tag}{i}", amplitude=1.0, center=0.2 + i % 8, sigma=1.0) for i in range(n_peaks)]
        values = {f"{tag}{i}.{k}": v for i in range(n_peaks)
                  for k, v in (("amplitude", 1.0), ("center", 0.2 + i % 8), ("sigma", 1.0))}
        return compose(peaks).build().model_dump_json(), json.dumps(values)

    x = np.linspace(-5.0, 5.0, 200)
    y = 2.0 * np.exp(-((x - 0.3) ** 2) / 2.0)
    data = json.dumps({"x": [[v] for v in x.tolist()], "y": y.tolist()})
    graph, params = problem()
    options = FitOptions().model_dump_json()
    arrays = (x, y, None, [y.size], 1, options)
    glitches = json.dumps({"window_x": 0.5, "k_mad": 6.0, "min_neighbours": 3})
    starts = np.array([[1.0, 0.0, 1.0], [2.0, 0.5, 0.8]])

    def numpy_fit():
        text, curve = _core.fit_arrays_numpy(graph, *arrays)
        return text + curve.tobytes().hex()

    ENTRIES = {
        "warmup": _core.warmup,
        "bands": lambda: _core.bands(graph, _core.fit(graph, data, options), x, 1, 0.95),
        "deglitch_batch": lambda: _core.deglitch_batch([x] * 8, [y] * 8, None, glitches),
        "fit": lambda: _core.fit(graph, data, options),
        "evaluate": lambda: _core.evaluate(graph, params, data),
        "evaluate_components": lambda: _core.evaluate_components(graph, params, data),
        "fit_arrays": lambda: _core.fit_arrays(graph, *arrays),
        "fit_arrays_numpy": numpy_fit,
        "fit_arrays_batch": lambda: _core.fit_arrays_batch(graph, *arrays),
        "fit_multistart_arrays": lambda: _core.fit_multistart_arrays(graph, starts, *arrays),
    }

    def in_child(work):
        \"\"\"What `work` returns in a forked child, "hang" when it does not end in time.\"\"\"
        read, write = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.close(read)
            try:
                answer = work()
            except BaseException as error:
                answer = f"raised {error!r}"
            with os.fdopen(write, "w") as out:
                out.write(answer)
            os._exit(0)
        os.close(write)
        ready, _, _ = select.select([read], [], [], LIMIT)
        if not ready:
            os.kill(pid, signal.SIGKILL)
        with os.fdopen(read) as source:
            answer = source.read() if ready else "hang"
        os.waitpid(pid, 0)
        return answer
    """,
)


def _run(body: str, *, threads: int, limit: int = _LIMIT) -> Any:
    """Run the prelude and ``body`` in a fresh interpreter; return its JSON line."""
    env = os.environ | {"RAYON_NUM_THREADS": str(threads), "OPENBLAS_NUM_THREADS": "1"}
    script = f"LIMIT = {limit}\n" + _PRELUDE + textwrap.dedent(body)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


_ENTRIES = (
    "bands",
    "deglitch_batch",
    "evaluate",
    "evaluate_components",
    "fit",
    "fit_arrays",
    "fit_arrays_batch",
    "fit_arrays_numpy",
    "fit_multistart_arrays",
    "warmup",
)


def test_every_entry_point_with_a_pool_is_tested() -> None:
    """A new entry point that uses the pool has to be added to the tests here."""
    if not LIB_RS.is_file():
        pytest.skip(f"crate source not available at {LIB_RS}")
    parts = re.split(r"^#\[pyfunction\b", LIB_RS.read_text(encoding="utf-8"), flags=re.MULTILINE)[
        1:
    ]
    bodies = {re.search(r"\bfn (\w+)", p)[1]: p[: p.index("\n}\n")] for p in parts}  # ty: ignore[not-subscriptable]
    users = {name for name, body in bodies.items() if re.search(r"\bin_pool\(|\bpool::", body)}
    assert users == set(_ENTRIES)


def test_every_exception_class_is_built_when_the_module_is_loaded() -> None:
    """A class that is first looked up in a call can leave a child waiting for it."""
    source = LIB_RS.parent
    if not source.is_dir():
        pytest.skip(f"crate source not available at {source}")
    errors = (source / "errors.rs").read_text(encoding="utf-8")
    imported = set(re.findall(r"^pyo3::import_exception!\([\w.]+, (\w+)\);", errors, re.MULTILINE))
    prepared = re.findall(r"(\w+)::type_object", (source / "fork.rs").read_text(encoding="utf-8"))
    assert imported
    assert set(prepared) == imported


@pytest.fixture(scope="module")
def answers() -> dict[str, list[str]]:
    """Per entry point: the answer before the fork, in a child, in its child, and after the forks."""
    return _run(
        """
        def grandchild(work):
            mine = work()
            return json.dumps([mine, in_child(work)])

        out = {}
        for name, work in ENTRIES.items():
            before = work()
            answer = in_child(lambda: grandchild(work))
            child, its_child = json.loads(answer) if answer.startswith("[") else (answer, answer)
            out[name] = [before, child, its_child, work()]
        print(json.dumps(out))
        """,
        threads=3,
        limit=10,
    )


@pytest.mark.parametrize("entry", _ENTRIES)
def test_a_child_answers_as_its_parent(entry: str, answers: dict[str, list[str]]) -> None:
    """Child, grandchild and the parent afterwards give the answer from before the fork, bit for bit."""
    before, child, grandchild, after = answers[entry]
    assert child == before
    assert grandchild == before
    assert after == before


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc/self/task")
def test_the_child_has_workers_of_its_own_and_the_parent_keeps_its_pool() -> None:
    """The child builds a pool of the same size; a fork starts no further worker in the parent."""
    out = _run(
        """
        def workers():
            names = [open(f"/proc/self/task/{t}/comm").read().strip() for t in os.listdir("/proc/self/task")]
            return sorted(n for n in names if n.startswith("spectrafit-"))

        def child():
            first = workers()
            _core.warmup()
            return json.dumps([first, workers()])

        _core.warmup()
        before = workers()
        answer = in_child(child)
        _core.warmup()
        print(json.dumps([before, answer, workers()]))
        """,
        threads=3,
    )
    pool = ["spectrafit-0", "spectrafit-1", "spectrafit-2"]
    assert out[0] == pool
    assert json.loads(out[1]) == [[], pool]
    assert out[2] == pool


def test_a_multiprocessing_pool_with_fork_fits() -> None:
    """The way a user meets it: a fit, then ``multiprocessing`` with ``fork``."""
    out = _run(
        """
        import multiprocessing

        def task(_):
            return _core.fit(graph, data, options)

        mine = task(0)
        with multiprocessing.get_context("fork").Pool(2) as pool:
            theirs = pool.map_async(task, range(4)).get(LIMIT)
        print(json.dumps([t == mine for t in theirs]))
        """,
        threads=2,
    )
    assert out == [True] * 4


@pytest.mark.parametrize("threads", [1, 2])
def test_a_fork_while_another_thread_is_in_a_core_call(threads: int) -> None:
    """The child does not wait for a lock that the other thread held at the fork.

    With one worker there is no pool, so what is left are the locks. Without the
    hooks about one child in five hangs.
    """
    out = _run(
        """
        import threading
        big = [problem(40, f"t{t}_") for t in range(40)]
        expected = ENTRIES["evaluate"]()
        stop = threading.Event()

        def busy(k):
            while not stop.is_set():
                _core.evaluate(*big[k % len(big)], data)
                k += 1

        others = [threading.Thread(target=busy, args=(7 * k,), daemon=True) for k in range(2)]
        for t in others:
            t.start()
        answers = []
        for _ in range(60):
            answers.append(in_child(ENTRIES["evaluate"]))
            if answers[-1] == "hang":
                break
        stop.set()
        for t in others:
            t.join()
        print(json.dumps([len(answers), sum(a == expected for a in answers)]))
        """,
        threads=threads,
    )
    assert out == [60, 60]


def test_two_threads_may_fork_at_the_same_time() -> None:
    """No fork waits for a thread that is between its own fork and the GIL.

    The hook registered here runs in the parent after each fork and lets the
    other thread have the GIL.
    """
    script = """
import faulthandler, os, threading, time, warnings
warnings.simplefilter("ignore", DeprecationWarning)
faulthandler.dump_traceback_later(LIMIT, exit=True)  # works while a hung thread has the GIL
os.register_at_fork(after_in_parent=lambda: time.sleep(0.002))
from spectrafit_core import _core

def forks():
    for _ in range(40):
        pid = os.fork()
        if pid == 0:
            os._exit(0)
        os.waitpid(pid, 0)

threads = [threading.Thread(target=forks, daemon=True) for _ in range(2)]
for t in threads:
    t.start()
for t in threads:
    t.join()
print("done", flush=True)
"""
    out = subprocess.run(
        [sys.executable, "-c", f"LIMIT = {_LIMIT}\n{script}"],
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    assert out.stdout.strip() == "done", out.stderr


@pytest.mark.parametrize("threads", [1, 3])
def test_a_fork_during_the_first_fit_of_the_process(threads: int) -> None:
    """With the engine loaded, the child does not wait for a value of the first fit.

    Each trial needs a process that has not called the engine yet. Without the
    preparation at load more than a third of the children hang.
    """
    script = """
import threading

def busy():
    ENTRIES["fit_arrays"]()

other = threading.Thread(target=busy, daemon=True)
other.start()
end = time.perf_counter() + DELAY
while time.perf_counter() < end:
    pass
answer = in_child(ENTRIES["fit_arrays"])
other.join()
print(answer == ENTRIES["fit_arrays"](), flush=True)
"""
    env = os.environ | {"RAYON_NUM_THREADS": str(threads), "OPENBLAS_NUM_THREADS": "1"}
    trials = [
        subprocess.Popen(
            [sys.executable, "-c", f"LIMIT = {_LIMIT}\nDELAY = {k * 2.5e-4}\n{_PRELUDE}{script}"],
            stdout=subprocess.PIPE,
            text=True,
            env=env,
        )
        for k in range(8)
    ]
    assert [t.communicate(timeout=600)[0].strip() for t in trials] == ["True"] * 8


def test_unseeded_fits_in_sibling_processes_draw_different_seeds() -> None:
    """Two children of one process, and the process itself, search with seeds of their own."""
    seeds = _run(
        """
        wide = json.loads(graph)
        for node in wide["nodes"]:
            for parameter in node["parameters"].values():
                parameter["min"], parameter["max"] = 0.05, 5.0
        wide = json.dumps(wide)
        search = FitOptions(solver="global", max_iterations=2).model_dump_json()

        def seed():
            return str(json.loads(_core.fit(wide, data, search))["rng"]["seed"])

        seed()
        print(json.dumps([in_child(seed), in_child(seed), seed()]))
        """,
        threads=1,
    )
    assert all(s.isdigit() for s in seeds)
    assert len(set(seeds)) == 3
