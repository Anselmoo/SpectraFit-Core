"""Point counts on every result.

Every result reports ``n_points`` (all points, masked ones included) and
``n_points_used`` (the points the fit used), masked request or not, on every
solver and through every entry point: ``fit``, the JSON ``_core.fit``,
``_core.fit_arrays``, ``_core.fit_arrays_numpy``, the batch and the
multi-start fits, and on every dataset slice. ``dof`` is
``max(n_points_used - n_free, 1)``, with a ``dof_clamped`` warning exactly
when the clamp applies. A request without a mask echoes no mask.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from spectrafit_core import FitGraph, FitOptions, FitResult, MeasurementData, _core, fit
from spectrafit_core.batch import fit_batch
from spectrafit_core.compose import compose, gaussian
from spectrafit_core.multistart import fit_multistart

N = 80
N_FREE = 3
SOLVERS = [
    "lm",
    "lm-legacy",
    "trf",
    "geodesic",
    "dogleg",
    "newton-cg",
    "irls:huber",
    "irls:bisquare",
    "global",
    "varpro",
    "auto",
]


def _graph() -> FitGraph:
    return compose([gaussian("g", amplitude=2.5, center=0.2, sigma=0.9)]).build()


def _graph_json() -> str:
    return _graph().model_dump_json()


def _xy(n: int = N, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    x = np.linspace(-4.0, 4.0, n)
    rng = np.random.default_rng(seed)
    y = 3.0 * np.exp(-((x - 0.4) ** 2) / (2.0 * 0.7**2)) + 0.02 * rng.standard_normal(n)
    return x, y


def _data(n: int = N, seed: int = 0) -> MeasurementData:
    x, y = _xy(n, seed)
    return MeasurementData(x=x.tolist(), y=y.tolist())


def _options(solver: str) -> FitOptions:
    return FitOptions(
        solver=solver,
        max_iterations=25 if solver == "global" else 200,
        seed=42 if solver == "global" else None,
    )


def _assert_counts(result: FitResult, n_points: int, n_used: int) -> None:
    assert (result.n_points, result.n_points_used) == (n_points, n_used)
    raw = n_used - N_FREE
    assert result.dof == max(raw, 1)
    clamped = any(w.kind == "dof_clamped" for w in result.warnings)
    assert clamped == (raw < 1)


@pytest.mark.parametrize("solver", SOLVERS)
def test_unmasked_fit_carries_the_counts_on_every_solver(solver: str) -> None:
    result = fit(_graph(), _data(), _options(solver))
    _assert_counts(result, N, N)
    assert result.mask is None
    wire = json.loads(result.model_dump_json())
    assert (wire["n_points"], wire["n_points_used"]) == (N, N)


@pytest.mark.parametrize("solver", SOLVERS)
def test_unmasked_slices_carry_the_counts_on_every_solver(solver: str) -> None:
    result = fit(_graph(), [_data(seed=1), _data(N + 7, seed=2)], _options(solver))
    _assert_counts(result, 2 * N + 7, 2 * N + 7)
    assert result.dataset_slices is not None
    assert [(s.n_points, s.n_points_used) for s in result.dataset_slices] == [
        (N, N),
        (N + 7, N + 7),
    ]
    assert all(s.mask is None for s in result.dataset_slices)


def test_json_and_array_entry_points_carry_the_counts() -> None:
    x, y = _xy()
    options = _options("lm").model_dump_json()
    via_json = json.loads(_core.fit(_graph_json(), _data().model_dump_json(), options))
    via_arrays = json.loads(_core.fit_arrays(_graph_json(), x, y, None, [N], 1, options))
    compact, best_fit = _core.fit_arrays_numpy(_graph_json(), x, y, None, [N], 1, options)
    via_numpy = json.loads(compact)
    for wire in (via_json, via_arrays, via_numpy):
        assert (wire["n_points"], wire["n_points_used"]) == (N, N)
        assert "mask" not in wire
    assert best_fit.shape == (N,)


def test_dof_is_clamped_from_the_used_points() -> None:
    result = fit(_graph(), _data(n=3), _options("lm"))
    _assert_counts(result, 3, 3)
    assert result.dof == 1


def test_batch_items_and_multistart_rows_carry_the_counts() -> None:
    mask = np.arange(N) < 5
    x, y = _xy()
    masked = MeasurementData(x=x.tolist(), y=y.tolist(), mask=mask.tolist())
    items = fit_batch(_graph(), [_data(), masked, _data(N + 3, seed=4)])
    assert all(isinstance(item, FitResult) for item in items)
    counts = [(r.n_points, r.n_points_used) for r in items if isinstance(r, FitResult)]
    assert counts == [(N, N), (N, N - 5), (N + 3, N + 3)]
    starts = np.array([[2.5, 0.2, 0.9], [3.0, 0.4, 0.7]])
    for data, used in ((_data(), N), (masked, N - 5)):
        outcome = fit_multistart(_graph(), starts, data)
        assert len(outcome.rows) == 2
        for row in outcome.rows:
            assert isinstance(row, FitResult)
            _assert_counts(row, N, used)


def test_a_result_without_counts_still_loads() -> None:
    """A stored result written before every result carried the counts."""
    wire = json.loads(fit(_graph(), _data(), _options("lm")).model_dump_json())
    del wire["n_points"], wire["n_points_used"]
    old = FitResult.model_validate(wire)
    assert (old.n_points, old.n_points_used) == (None, None)
