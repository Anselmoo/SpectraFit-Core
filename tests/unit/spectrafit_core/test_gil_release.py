"""The PyO3 entry points release the GIL while the solver runs.

A pure-Python spinner thread must keep running while the main thread is inside
a fit, and fits run from several Python threads must give the same results as
the same fits run one after another.
"""

from __future__ import annotations

import faulthandler
import json
import os
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import numpy.typing as npt
import pytest
from spectrafit_core import _core

_OPTIONS = json.dumps({"solver": "lm", "max_iterations": 200, "tolerance": 1e-12})


def _gaussian_problem(
    n: int,
    center: float = 0.3,
) -> tuple[str, npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    start = {"amplitude": 1.0, "center": 0.1, "sigma": 1.0}
    graph = {
        "schema_version": "0.1",
        "expr_edges": [],
        "nodes": [
            {
                "id": "g",
                "model_type": "gaussian",
                "parameters": {
                    k: {"value": v, "min": None, "max": None, "vary": True}
                    for k, v in start.items()
                },
            },
        ],
    }
    x = np.linspace(-5.0, 5.0, n)
    y = 2.0 * np.exp(-((x - center) ** 2) / (2.0 * 1.3**2))
    return json.dumps(graph), x, y


def _spin_count(stop: threading.Event, counter: list[int]) -> None:
    while not stop.is_set():
        counter[0] += 1


def _spinner_ticks_while(work: Callable[[], object]) -> tuple[int, float]:
    stop = threading.Event()
    counter = [0]
    spinner = threading.Thread(target=_spin_count, args=(stop, counter))
    spinner.start()
    t0 = time.perf_counter()
    work()
    elapsed = time.perf_counter() - t0
    stop.set()
    spinner.join()
    return counter[0], elapsed


def test_capabilities_declares_gil_release() -> None:
    caps = json.loads(_core.capabilities())
    assert caps["releases_gil"] is True


def _call_fit_json() -> Callable[[], object]:
    graph_json, x, y = _gaussian_problem(400_000)
    data_json = json.dumps({"x": [[v] for v in x.tolist()], "y": y.tolist()})
    return lambda: _core.fit(graph_json, data_json, _OPTIONS)


def _call_fit_arrays() -> Callable[[], object]:
    graph_json, x, y = _gaussian_problem(1_000_000)
    return lambda: _core.fit_arrays(graph_json, x, y, None, [len(y)], 1, _OPTIONS)


def _call_fit_arrays_numpy() -> Callable[[], object]:
    graph_json, x, y = _gaussian_problem(1_000_000)
    return lambda: _core.fit_arrays_numpy(graph_json, x, y, None, [len(y)], 1, _OPTIONS)


def _call_fit_arrays_batch() -> Callable[[], object]:
    graph_json, x, y = _gaussian_problem(250_000)
    xs, ys = np.tile(x, 4), np.tile(y, 4)
    return lambda: _core.fit_arrays_batch(
        graph_json,
        xs,
        ys,
        None,
        [len(y)] * 4,
        1,
        _OPTIONS,
        threads=1,
    )


def _call_evaluate() -> Callable[[], object]:
    graph_json, x, _y = _gaussian_problem(2_000_000)
    params_json = json.dumps({"g.amplitude": 1.0, "g.center": 0.1, "g.sigma": 1.0})
    data_json = json.dumps({"x": [[v] for v in x.tolist()], "y": [0.0] * len(x)})
    return lambda: _core.evaluate(graph_json, params_json, data_json)


def _call_kernel_jacobian() -> Callable[[], object]:
    x = np.linspace(-5.0, 5.0, 200_000)
    params_json = json.dumps({"amplitude": 1.0, "center": 0.1, "sigma": 0.5, "gamma": 0.3})
    return lambda: _core.kernel_jacobian("true_voigt", params_json, x)


def _call_check_jvp() -> Callable[[], object]:
    points_json = json.dumps([[v] for v in np.linspace(-5.0, 5.0, 50_000).tolist()])
    params_json = json.dumps({"amplitude": 1.0, "center": 0.1, "sigma": 0.5, "gamma": 0.3})
    return lambda: _core.check_jvp("true_voigt", params_json, points_json, "{}")


def _call_eigh() -> Callable[[], object]:
    a = np.random.default_rng(1).normal(size=(300, 300))
    request = json.dumps({"matrix": {"re": (a + a.T).tolist()}})
    return lambda: _core.eigh(request)


@pytest.mark.parametrize(
    "make_call",
    [
        _call_fit_json,
        _call_fit_arrays,
        _call_fit_arrays_numpy,
        _call_fit_arrays_batch,
        _call_evaluate,
        _call_kernel_jacobian,
        _call_check_jvp,
        _call_eigh,
    ],
    ids=[
        "fit",
        "fit_arrays",
        "fit_arrays_numpy",
        "fit_arrays_batch",
        "evaluate",
        "kernel_jacobian",
        "check_jvp",
        "eigh",
    ],
)
def test_python_thread_progresses_during_call(
    make_call: Callable[[], Callable[[], object]],
) -> None:
    """Runtime check per entry point: a GIL-holding solve starves the spinner.

    A non-detaching ``enter_core``, or a solve moved out of it, makes the
    spinner rate during the call fall far below 20 % of the idle rate.
    """
    call = make_call()
    call()  # warm-up: first-call costs are not part of the measurement
    busy_ticks, busy_seconds = _spinner_ticks_while(call)
    idle_ticks, idle_seconds = _spinner_ticks_while(lambda: time.sleep(busy_seconds))
    busy_rate = busy_ticks / busy_seconds
    idle_rate = idle_ticks / idle_seconds
    assert busy_rate >= 0.2 * idle_rate, (
        f"spinner rate during call {busy_rate:.0f}/s < 20 % of idle rate {idle_rate:.0f}/s "
        f"(call took {busy_seconds:.3f} s)"
    )


def _raw_fit(problem: tuple[str, npt.NDArray[np.float64], npt.NDArray[np.float64]]) -> str:
    graph_json, x, y = problem
    return _core.fit_arrays(graph_json, x, y, None, [len(y)], 1, _OPTIONS, threads=1)


@pytest.fixture
def deadline() -> Iterator[None]:
    """End the process with a traceback of every thread if a test hangs for 120 s."""
    faulthandler.dump_traceback_later(120, exit=True)
    yield
    faulthandler.cancel_dump_traceback_later()


@pytest.mark.usefixtures("deadline")
def test_threaded_fits_equal_serial_fits() -> None:
    problems = [_gaussian_problem(2000, center=0.01 * i) for i in range(32)]

    def run(p: tuple[str, npt.NDArray[np.float64], npt.NDArray[np.float64]]) -> str:
        graph_json, x, y = p
        return _core.fit_arrays(graph_json, x, y, None, [len(y)], 1, _OPTIONS)

    serial = [run(p) for p in problems]
    with ThreadPoolExecutor(max_workers=8) as pool:
        threaded = list(pool.map(run, problems))
    assert [json.loads(r) for r in threaded] == [json.loads(r) for r in serial]


@pytest.mark.bench
@pytest.mark.skipif((os.process_cpu_count() or 1) < 4, reason="needs four cores")
@pytest.mark.usefixtures("deadline")
def test_threadpool4_speedup() -> None:
    """32 fits on four Python threads run at least 2.5 times as fast as one by one.

    The native binding is called, not ``fit``: ``fit`` validates the result in
    Python under the GIL. A loaded machine cannot show the speed-up, so the test
    is left out of the default run.
    """
    problems = [_gaussian_problem(20_000, center=0.01 * i) for i in range(32)]
    _raw_fit(problems[0])  # warm-up
    start = time.perf_counter()
    serial = [_raw_fit(p) for p in problems]
    serial_seconds = time.perf_counter() - start
    with ThreadPoolExecutor(max_workers=4) as pool:
        start = time.perf_counter()
        threaded = list(pool.map(_raw_fit, problems))
        threaded_seconds = time.perf_counter() - start
    assert [json.loads(r) for r in threaded] == [json.loads(r) for r in serial]
    assert serial_seconds >= 2.5 * threaded_seconds, (
        f"serial {serial_seconds:.3f} s, four threads {threaded_seconds:.3f} s"
    )
