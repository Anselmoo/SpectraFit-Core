"""Native batch fit: many spectra, same graph, one call.

Each outcome equals the single ``fit`` call on that spectrum (parameters and
chi2 compared exactly), order is kept, spectra may differ in length, a spectrum
the engine rejects or whose result does not validate yields a ``BatchItemError``
at its index, and one the fit fails on numerically yields a failed ``FitResult``,
while the others succeed.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from numpy.typing import NDArray
from spectrafit_core import FitGraph, FitOptions, FitResult, MeasurementData, _core, fit
from spectrafit_core.batch import BatchItemError, _parse_batch, fit_batch
from spectrafit_core.compose import compose, gaussian
from spectrafit_core.exceptions import SpecificationError, SpectraFitError


def _graph() -> FitGraph:
    return compose(
        [
            gaussian("a", amplitude=4.0, center=-2.1, sigma=0.6),
            gaussian("b", amplitude=2.5, center=0.2, sigma=0.5),
            gaussian("c", amplitude=3.0, center=2.2, sigma=0.7),
        ],
    ).build()


def _spectrum(seed: int, n: int, *, with_sigma: bool = False) -> MeasurementData:
    rng = np.random.default_rng(seed)
    x = np.linspace(-5.0, 5.0, n)
    s = 0.01 * seed

    def g(a: float, c: float, w: float) -> NDArray[np.float64]:
        return a * np.exp(-((x - c) ** 2) / (2.0 * w * w))

    y = g(5.0, -2.0 + s, 0.5) + g(3.0, -s, 0.6) + g(4.0, 2.0 + s, 0.8)
    y = y + 0.02 * rng.standard_normal(n)
    sigma = np.full(n, 0.02) if with_sigma else None
    return MeasurementData(
        x=x.tolist(),
        y=y.tolist(),
        sigma=None if sigma is None else sigma.tolist(),
    )


def _values(r: FitResult) -> dict[str, float]:
    return {k: p.value for k, p in r.parameters.items()}


@pytest.mark.parametrize("threads", [None, 1, 2, 8])
def test_fit_batch_equals_fit_loop(threads: int | None) -> None:
    graph = _graph()
    data = [_spectrum(i, 300 + 41 * i, with_sigma=i % 3 == 0) for i in range(12)]
    loop = [fit(graph, d) for d in data]
    batch = fit_batch(graph, data, threads=threads)
    assert len(batch) == len(data)
    for single, item in zip(loop, batch, strict=True):
        assert isinstance(item, FitResult)
        assert _values(item) == _values(single)
        assert item.chi2 == single.chi2
        assert item.n_iter == single.n_iter


def test_fit_batch_raw_items_keep_input_order() -> None:
    data = [_spectrum(i, 150 + 10 * i) for i in range(5)]
    x = np.concatenate([np.asarray(d.x, dtype=np.float64).ravel() for d in data])
    y = np.concatenate([np.asarray(d.y, dtype=np.float64) for d in data])
    raw = json.loads(
        _core.fit_arrays_batch(
            _graph().model_dump_json(),
            x,
            y,
            None,
            [len(d.y) for d in data],
            1,
            FitOptions().model_dump_json(),
            threads=2,
        ),
    )
    assert [item["index"] for item in raw] == list(range(5))
    assert all(set(item) == {"index", "result"} for item in raw)


def test_error_item_becomes_batch_item_error() -> None:
    good = fit(_graph(), _spectrum(0, 100)).model_dump_json()
    raw = f'[{{"index":0,"result":{good}}},{{"index":1,"error":"evaluation error: x"}}]'
    out = _parse_batch(raw)
    assert isinstance(out[0], FitResult)
    assert out[1] == BatchItemError(index=1, message="evaluation error: x")


def test_has_sigma_length_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError, match="has_sigma"):
        _core.fit_arrays_batch(
            _graph().model_dump_json(),
            np.zeros(3),
            np.zeros(3),
            np.ones(3),
            [3],
            1,
            FitOptions().model_dump_json(),
            has_sigma=[True, False],
        )


def test_item_with_a_non_finite_model_is_a_failed_result_end_to_end() -> None:
    """A spectrum whose residuals overflow (y = 1e300: the cost is not finite)
    is a failed ``FitResult`` at its index (``numerical_error``, NaN
    statistics), not an error; the good spectra around it are still returned
    and equal the single fits."""
    graph = _graph()
    good_a = _spectrum(1, 250)
    good_b = _spectrum(2, 310)
    x = np.linspace(-5.0, 5.0, 200)
    huge = MeasurementData(x=x.tolist(), y=np.full(200, 1e300).tolist())
    out = fit_batch(graph, [good_a, huge, good_b], threads=2)
    assert len(out) == 3
    failed = out[1]
    assert isinstance(failed, FitResult)
    assert failed.success is False
    assert failed.termination == "numerical_error"
    assert math.isnan(failed.chi2)
    assert failed.cost_history == []
    for item, single in ((out[0], fit(graph, good_a)), (out[2], fit(graph, good_b))):
        assert isinstance(item, FitResult)
        assert _values(item) == _values(single)
        assert item.chi2 == single.chi2


def test_item_whose_result_fails_validation_is_isolated() -> None:
    """A result that does not validate (here a negative chi2) becomes a
    BatchItemError at its index; the items around it are kept."""
    good = fit(_graph(), _spectrum(0, 100)).model_dump_json()
    bad = json.loads(good)
    bad["chi2"] = -1.0
    raw = f'[{{"index":0,"result":{good}}},{{"index":1,"result":{json.dumps(bad)}}}]'
    out = _parse_batch(raw)
    assert isinstance(out[0], FitResult)
    assert isinstance(out[1], BatchItemError)
    assert out[1].index == 1
    assert out[1].message.startswith("result validation failed")


def test_fit_batch_rejects_zero_threads() -> None:
    with pytest.raises(SpecificationError, match="threads") as info:
        fit_batch(_graph(), [_spectrum(0, 100)], threads=0)
    assert isinstance(info.value, SpectraFitError)
    assert isinstance(info.value, ValueError)
    with pytest.raises(ValueError, match="threads"):
        _core.fit_arrays_batch(
            _graph().model_dump_json(),
            np.zeros(3),
            np.zeros(3),
            None,
            [3],
            1,
            FitOptions().model_dump_json(),
            threads=0,
        )


def test_engine_rejection_is_a_domain_error() -> None:
    """An argument the engine rejects reaches the caller as SpecificationError."""
    data = [_spectrum(0, 100), MeasurementData(x=[[0.0, 1.0]] * 3, y=[1.0, 2.0, 3.0])]
    with pytest.raises(SpectraFitError):
        fit_batch(_graph(), data)


def test_a_graph_that_cannot_be_fitted_raises_once_for_the_whole_call() -> None:
    graph = _graph()
    del graph.nodes[0].parameters["sigma"]
    with pytest.raises(SpecificationError) as info:
        fit_batch(graph, [_spectrum(0, 100), _spectrum(1, 100)])
    assert info.value.kind == "missing_parameter"
    assert (info.value.node, info.value.param) == (graph.nodes[0].id, "sigma")


@pytest.mark.parametrize("threads", [1, 8])
def test_compact_results_keep_every_remaining_bit(threads: int) -> None:
    """Compact mode: per-point arrays other than best_fit are
    dropped; every other field equals the full result exactly."""
    graph = _graph()
    data = [_spectrum(i, 200 + 50 * i, with_sigma=i % 2 == 0) for i in range(6)]
    full = fit_batch(graph, data, threads=threads)
    compact = fit_batch(graph, data, threads=threads, compact=True)
    dropped = {"residuals", "init_fit", "components", "dataset_slices"}
    for f, c in zip(full, compact, strict=True):
        assert isinstance(f, FitResult)
        assert isinstance(c, FitResult)
        assert c.residuals == []
        assert c.init_fit == []
        assert c.components == {}
        assert c.dataset_slices is None
        assert c.model_dump(exclude=dropped) == f.model_dump(exclude=dropped)
        assert np.array_equal(
            np.asarray(c.best_fit).view(np.uint64),
            np.asarray(f.best_fit).view(np.uint64),
        )


def test_fit_batch_empty_input() -> None:
    assert fit_batch(_graph(), []) == []
