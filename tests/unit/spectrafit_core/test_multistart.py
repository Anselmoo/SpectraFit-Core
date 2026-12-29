"""Multi-start fit: one data set, many starts, one native call.

Row ``i`` is start ``i`` and equals the single ``fit`` from that start (free
values and chi2 compared bit for bit) at every thread count; a wrong-shaped
``starts`` raises ``SpecificationError`` naming ``starts``.
"""

from __future__ import annotations

import numpy as np
import pytest
from spectrafit_core import FitGraph, FitOptions, FitResult, MeasurementData, fit
from spectrafit_core.compose import compose, gaussian
from spectrafit_core.exceptions import SpecificationError
from spectrafit_core.multistart import (
    MultistartResult,
    MultistartRowError,
    _parse_multistart,
    fit_multistart,
)


def _graph() -> FitGraph:
    return compose([gaussian("g", amplitude=2.0, center=0.0, sigma=0.8)]).build()


def _data() -> MeasurementData:
    x = np.linspace(-4.0, 4.0, 200)
    rng = np.random.default_rng(3)
    y = 3.0 * np.exp(-((x - 0.5) ** 2) / (2.0 * 0.6**2)) + 0.02 * rng.standard_normal(x.size)
    return MeasurementData(x=x.tolist(), y=y.tolist())


def _starts(n: int) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n, endpoint=False)
    return np.column_stack([1.0 + 3.0 * t, -2.0 + 4.0 * t, 0.3 + 1.2 * t])


def _single(start: np.ndarray, keys: list[str]) -> FitResult:
    graph = _graph()
    for key, value in zip(keys, start, strict=True):
        node_id, name = key.split(".")
        node = next(n for n in graph.nodes if n.id == node_id)
        node.parameters[name] = node.parameters[name].model_copy(update={"value": float(value)})
    return fit(graph, _data())


@pytest.mark.parametrize("threads", [None, 1, 2, 8])
def test_rows_equal_single_fits_in_start_order(threads: int | None) -> None:
    starts = _starts(32)
    out = fit_multistart(_graph(), starts, _data(), threads=threads)
    assert isinstance(out, MultistartResult)
    assert out.free_keys == ["g.amplitude", "g.center", "g.sigma"]
    assert len(out.rows) == len(starts)
    for i, row in enumerate(out.rows):
        assert isinstance(row, FitResult), i
        single = _single(starts[i], out.free_keys)
        assert row.chi2 == single.chi2, i
        for key in out.free_keys:
            assert row.parameters[key].value == single.parameters[key].value, (i, key)


def test_free_keys_equal_the_covariance_order() -> None:
    out = fit_multistart(_graph(), _starts(2), _data())
    assert out.free_keys == fit(_graph(), _data()).covariance_param_order


def test_wrong_width_names_starts() -> None:
    bad = np.column_stack([_starts(4), np.ones(4)])
    with pytest.raises(SpecificationError, match="starts"):
        fit_multistart(_graph(), bad, _data())


@pytest.mark.parametrize(
    "starts",
    [np.ones(3), np.ones((2, 3, 1)), np.array([[1.0, np.nan, 1.0]])],
)
def test_malformed_starts_are_refused(starts: np.ndarray) -> None:
    with pytest.raises(SpecificationError, match="starts"):
        fit_multistart(_graph(), starts, _data())


def test_threads_below_one_is_refused() -> None:
    with pytest.raises(SpecificationError, match="threads"):
        fit_multistart(_graph(), _starts(2), _data(), threads=0)


def test_compact_rows_keep_their_scalars() -> None:
    full = fit_multistart(_graph(), _starts(3), _data())
    compact = fit_multistart(_graph(), _starts(3), _data(), compact=True)
    for a, b in zip(full.rows, compact.rows, strict=True):
        assert isinstance(a, FitResult)
        assert isinstance(b, FitResult)
        assert a.chi2 == b.chi2
        assert b.residuals == []


def test_error_rows_and_invalid_results_are_isolated() -> None:
    raw = (
        '{"free_keys":["g.amplitude"],"rows":['
        '{"index":0,"error":"boom"},'
        '{"index":1,"result":{"chi2":-1.0}},'
        '{"index":2,"result":{"schema_version":"0.2","chi2":1.0}}]}'
    )
    out = _parse_multistart(raw)
    assert out.rows[0] == MultistartRowError(index=0, message="boom")
    assert isinstance(out.rows[1], MultistartRowError)
    assert "validation" in out.rows[1].message
    assert isinstance(out.rows[2], FitResult)


def test_options_are_passed_through() -> None:
    out = fit_multistart(_graph(), _starts(2), _data(), FitOptions(solver="trf"))
    single = fit(_graph(), _data(), FitOptions(solver="trf"))
    assert isinstance(out.rows[0], FitResult)
    assert out.rows[0].termination == single.termination
