"""The raw result string does not depend on the thread count.

``tests/parity/test_thread_invariance.py`` compares parsed results. These tests
compare the strings the engine returns, byte for byte: one large 2-D fit at 1,
2 and 8 threads, and a batch at the same pool sizes against the single calls.
One batch item with a non-finite value becomes an error at its index.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from spectrafit_core import FitOptions, _core
from spectrafit_core.compose import compose, gaussian

_OPTIONS = FitOptions().model_dump_json()
_THREADS = (1, 2, 8)


def _gaussian2d() -> tuple[str, np.ndarray, np.ndarray]:
    """A 600 x 600 ``gaussian2d`` problem (360 000 points)."""
    start = {"amplitude": 2.0, "center_x": 0.3, "center_y": -0.6, "sigma_x": 0.8, "sigma_y": 1.1}
    parameters = {
        name: {"value": value, "min": None, "max": None, "vary": True}
        for name, value in start.items()
    }
    node = {"id": "g2", "model_type": "gaussian2d", "parameters": parameters}
    graph = json.dumps({"schema_version": "0.1", "nodes": [node], "expr_edges": []})
    axis = np.linspace(-3.0, 3.0, 600)
    xx, yy = np.meshgrid(axis, axis, indexing="ij")
    x = np.column_stack([xx.ravel(), yy.ravel()])
    y = 2.5 * np.exp(-((x[:, 0] - 0.4) ** 2) / 1.62 - (x[:, 1] + 0.7) ** 2 / 2.88)
    y += 0.01 * np.random.default_rng(7).standard_normal(y.size)
    return graph, np.ascontiguousarray(x.ravel()), y


def test_one_raw_string_at_every_thread_count() -> None:
    graph, x, y = _gaussian2d()
    raw = [_core.fit_arrays(graph, x, y, None, [y.size], 2, _OPTIONS, threads=k) for k in _THREADS]
    assert json.loads(raw[0])["success"] is True
    assert len(set(raw)) == 1


def _batch_problem() -> tuple[str, np.ndarray, list[np.ndarray]]:
    """One Gaussian graph, one axis and twelve noisy spectra."""
    graph = compose([gaussian("g", amplitude=1.0, center=0.2, sigma=1.0)]).build()
    x = np.linspace(-5.0, 5.0, 300)
    rng = np.random.default_rng(5)
    ys = [
        (1.0 + 0.2 * i) * np.exp(-((x - 0.05 * i) ** 2) / 2.0) + 0.01 * rng.standard_normal(x.size)
        for i in range(12)
    ]
    return graph.model_dump_json(), x, ys


def _batch(graph: str, x: np.ndarray, ys: list[np.ndarray], threads: int) -> str:
    return _core.fit_arrays_batch(
        graph,
        np.tile(x, len(ys)),
        np.concatenate(ys),
        None,
        [x.size] * len(ys),
        1,
        _OPTIONS,
        threads=threads,
    )


def _single(graph: str, x: np.ndarray, y: np.ndarray) -> object:
    return json.loads(_core.fit_arrays(graph, x, y, None, [x.size], 1, _OPTIONS))


def test_batch_raw_string_is_the_same_at_every_pool_size() -> None:
    graph, x, ys = _batch_problem()
    raw = [_batch(graph, x, ys, k) for k in _THREADS]
    assert len(set(raw)) == 1
    assert [item["result"] for item in json.loads(raw[0])] == [_single(graph, x, y) for y in ys]


@pytest.mark.parametrize("threads", _THREADS)
def test_a_non_finite_item_is_an_error_at_its_index(threads: int) -> None:
    graph, x, ys = _batch_problem()
    ys[3] = ys[3].copy()
    ys[3][0] = np.nan
    items = json.loads(_batch(graph, x, ys, threads))
    assert [item["index"] for item in items] == list(range(12))
    assert set(items[3]) == {"index", "error", "kind", "node", "param"}
    assert items[3]["kind"] == "non_finite_input"
    assert "dataset 3: y[0] is not finite" in items[3]["error"]
    for i, item in enumerate(items):
        if i != 3:
            assert item["result"] == _single(graph, x, ys[i]), i
