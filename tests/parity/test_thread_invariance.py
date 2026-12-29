"""A fit's result does not depend on its thread count.

Every parallel site of the engine is an order-preserving element-wise map with
no floating-point reduction split by work stealing
(``tests/meta/test_no_parallel_reductions.py``), so the same fit run with 1, 2
or 8 workers must give the same bits. The case is large enough (360 000
points) for the executor's point-parallel branches to switch on.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pytest
from spectrafit_core import FitGraph, FitOptions, ModelNodeSpec, ModelType, Parameter, _core

_START = {"amplitude": 2.0, "center_x": 0.3, "center_y": -0.6, "sigma_x": 0.8, "sigma_y": 1.1}


def _gaussian2d_case(n_side: int = 600) -> tuple[str, np.ndarray, np.ndarray]:
    """A 600 x 600 gaussian2d graph (5 free parameters) and noisy data."""
    g = np.linspace(-3.0, 3.0, n_side)
    xx, yy = np.meshgrid(g, g, indexing="ij")
    x = np.column_stack([xx.ravel(), yy.ravel()])
    y = 2.5 * np.exp(
        -((x[:, 0] - 0.4) ** 2) / (2 * 0.9**2) - ((x[:, 1] + 0.7) ** 2) / (2 * 1.2**2),
    )
    y = y + 0.01 * np.random.default_rng(7).standard_normal(y.size)
    graph = FitGraph(
        nodes=[
            ModelNodeSpec(
                id="g2",
                model_type=ModelType.GAUSSIAN2D,
                parameters={
                    k: Parameter(value=v, min=1e-3 if k.startswith("sigma") else None)
                    for k, v in _START.items()
                },
            ),
        ],
    )
    return graph.model_dump_json(), np.ascontiguousarray(x.ravel()), y


@pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="360 000-point case runs on the Linux CI runners only",
)
def test_gaussian2d_threads() -> None:
    """``threads`` in {1, 2, 8} on 360 000 points: parsed results are equal."""
    graph_json, x, y = _gaussian2d_case()
    options_json = FitOptions().model_dump_json()
    results = {
        k: json.loads(
            _core.fit_arrays(graph_json, x, y, None, [y.size], 2, options_json, threads=k),
        )
        for k in (1, 2, 8)
    }
    assert results[1]["success"] is True
    assert results[2] == results[1]
    assert results[8] == results[1]


def _three_peaks_case() -> tuple[str, np.ndarray, np.ndarray]:
    """Three bounded Gaussians with seeded noise on 240 points."""
    x = np.linspace(-6.0, 6.0, 240)
    truth = [(4.0, -2.7, 0.5), (2.5, 0.4, 0.9), (3.2, 3.1, 0.6)]
    y = sum(a * np.exp(-((x - c) ** 2) / (2 * s**2)) for a, c, s in truth)
    y = y + 0.02 * np.random.default_rng(11).standard_normal(x.size)
    graph = FitGraph(
        nodes=[
            ModelNodeSpec(
                id=name,
                model_type=ModelType.GAUSSIAN,
                parameters={
                    "amplitude": Parameter(value=1.0, min=0.0, max=10.0),
                    "center": Parameter(value=center, min=-6.0, max=6.0),
                    "sigma": Parameter(value=0.8, min=0.1, max=3.0),
                },
            )
            for name, center in (("a", -3.0), ("b", 0.0), ("c", 3.0))
        ],
    )
    return graph.model_dump_json(), x, y


@pytest.mark.parametrize("update", ["immediate", "generational"])
def test_global_search_is_bitwise_equal_across_threads(update: str) -> None:
    """A seeded global fit gives one result on 1, 2 and 8 threads; another seed another search."""
    graph_json, x, y = _three_peaks_case()

    def fit(seed: int, threads: int) -> dict:
        options = FitOptions(solver="global", seed=seed, de_update=update).model_dump_json()
        text = _core.fit_arrays(graph_json, x, y, None, [y.size], 1, options, threads=threads)
        return json.loads(text)

    by_seed = {seed: fit(seed, 1) for seed in (1, 42, 2**40 + 7)}
    for seed, one in by_seed.items():
        assert one["n_de_generations"] > 0
        for threads in (2, 8):
            assert fit(seed, threads) == one, (seed, threads)
    assert by_seed[1]["init_fit"] != by_seed[42]["init_fit"]
