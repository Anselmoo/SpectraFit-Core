r"""A fit that stops on a non-finite model is a loadable, honest ``FitResult``.

The case: a power law with offset, $A (x + x_0)^{-1/k}$, plus a Gaussian, on
$x \in [-1, 5]$ with $x_0 = 0.12$ at the start, so the model is not defined at
the points with $x + x_0 \le 0$ (NaN there). The joint solvers stop at once
with ``termination="numerical_error"``. Before the fix the engine wrote
``chi2 = 0.0`` (a perfect fit) and ``cost_history = [null]``, which
``FitResult`` refused with a raw pydantic error.

The result must load and say what happened: ``success`` False, ``chi2``,
``reduced_chi2``, ``r_squared``, ``aic`` and ``bic`` NaN (``null`` in JSON),
an empty ``cost_history`` (no finite cost was reached), and the per-point
arrays NaN where the model is. Checked for one dataset, two datasets (per-slice
``chi2``), a masked request, ``fit_batch`` and ``fit_multistart_arrays``, and
for the VarPro failure of a Gaussian started at ``sigma = 0`` on a data point.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from pydantic import ValidationError
from spectrafit_core import FitResult, _core
from spectrafit_core.result import result_from_json

_X = np.linspace(-1.0, 5.0, 121)
_BAD = _X + 0.12 <= 0.0  # the points where the start model is NaN
_Y = np.where(_BAD, 0.0, 2.0 * np.abs(_X + 0.1) ** (-1 / 1.5))
_Y = _Y + 0.3 * np.exp(-((_X - 3.0) ** 2) / (2 * 0.4**2)) + 5.0
_STATS = ("chi2", "reduced_chi2", "r_squared", "aic", "bic")
_UNAVAILABLE = ["chi2", "reduced_chi2", "aic", "bic", "r_squared", "rss"]


def _par(value: float) -> dict[str, float | bool | None]:
    return {"value": value, "vary": True, "min": None, "max": None}


_GRAPH = json.dumps(
    {
        "schema_version": "0.1",
        "expr_edges": [],
        "nodes": [
            {
                "id": "p",
                "model_type": "power_law_offset",
                "parameters": {"amplitude": _par(1.8), "offset": _par(0.12), "shape": _par(1.4)},
            },
            {
                "id": "g",
                "model_type": "gaussian",
                "parameters": {"amplitude": _par(0.2), "center": _par(3.0), "sigma": _par(0.5)},
            },
        ],
    },
)


def _options(solver: str = "lm") -> str:
    return json.dumps({"solver": solver, "max_iterations": 300, "tolerance": 1e-8})


def _assert_failed_honestly(result: FitResult) -> None:
    assert result.success is False
    assert result.termination == "numerical_error"
    assert result.message == "numerical_error"
    for name in _STATS:
        assert math.isnan(getattr(result, name)), name
    assert result.diagnostics_unavailable == _UNAVAILABLE
    written = json.loads(result.model_dump_json())
    assert written["diagnostics_unavailable"] == _UNAVAILABLE
    for name in _UNAVAILABLE:
        assert written[name] is None, name
    assert result.cost_history == []
    assert result.gradient_norm_history == []
    assert result.params_history == []


def test_unmasked_numerical_error_loads_with_nan_statistics() -> None:
    raw = _core.fit_arrays(_GRAPH, _X, _Y, None, [_X.size], 1, _options())
    wire = json.loads(raw)
    for name in _STATS:
        assert wire[name] is None, name
    assert wire["diagnostics_unavailable"] == _UNAVAILABLE
    result = FitResult.model_validate_json(raw)
    _assert_failed_honestly(result)
    nan_at = np.flatnonzero(~np.isfinite(np.asarray(result.best_fit)))
    np.testing.assert_array_equal(nan_at, np.flatnonzero(_BAD))


@pytest.mark.parametrize("solver", ["lm", "trf", "geodesic", "dogleg", "newton-cg"])
def test_every_tracking_solver_writes_no_non_finite_history(solver: str) -> None:
    raw = _core.fit_arrays(_GRAPH, _X, _Y, None, [_X.size], 1, _options(solver))
    _assert_failed_honestly(FitResult.model_validate_json(raw))


def test_two_datasets_load_with_nan_slice_chi2() -> None:
    x = np.concatenate([_X, _X])
    y = np.concatenate([_Y, _Y])
    result = FitResult.model_validate_json(
        _core.fit_arrays(_GRAPH, x, y, None, [_X.size, _X.size], 1, _options()),
    )
    _assert_failed_honestly(result)
    assert result.dataset_slices is not None
    for piece in result.dataset_slices:
        assert math.isnan(piece.chi2)


def test_masked_numerical_error_loads() -> None:
    mask = np.zeros(_X.size, dtype=bool)
    mask[-3:] = True  # masked points away from the undefined ones
    raw = _core.fit_arrays(_GRAPH, _X, _Y, None, [_X.size], 1, _options(), mask=mask)
    _assert_failed_honestly(result_from_json(raw, mask.tolist()))


def test_batch_and_multistart_rows_load() -> None:
    rows = json.loads(
        _core.fit_arrays_batch(_GRAPH, _X, _Y, None, [_X.size], 1, _options(), compact=True),
    )
    _assert_failed_honestly(FitResult.model_validate(rows[0]["result"]))
    start = {
        "p.amplitude": 1.8,
        "p.offset": 0.12,
        "p.shape": 1.4,
        "g.amplitude": 0.2,
        "g.center": 3.0,
        "g.sigma": 0.5,
    }
    keys: list[str] = json.loads(
        _core.fit_multistart_arrays(
            _GRAPH,
            np.zeros((0, len(start))),
            _X,
            _Y,
            None,
            [_X.size],
            1,
            _options(),
        ),
    )["free_keys"]
    starts = np.array([[start[k] for k in keys]])
    out = json.loads(
        _core.fit_multistart_arrays(_GRAPH, starts, _X, _Y, None, [_X.size], 1, _options()),
    )
    _assert_failed_honestly(FitResult.model_validate(out["rows"][0]["result"]))


@pytest.mark.parametrize("bounded", [False, True])
def test_varpro_numerical_failure_loads(*, bounded: bool) -> None:
    x = np.linspace(-8.0, 8.0, 151)
    y = 2.0 * np.exp(-((x - 0.5) ** 2) / 2.0) + 0.3 * x + 1.0
    amplitude = {"value": 1.3, "vary": True, "min": -100.0 if bounded else None, "max": None}
    graph = json.dumps(
        {
            "schema_version": "0.1",
            "expr_edges": [],
            "nodes": [
                {
                    "id": "p",
                    "model_type": "gaussian",
                    "parameters": {"amplitude": amplitude, "center": _par(0.0), "sigma": _par(0.0)},
                },
                {
                    "id": "b",
                    "model_type": "linear",
                    "parameters": {"slope": _par(1.6), "intercept": _par(0.2)},
                },
            ],
        },
    )
    raw = _core.fit_arrays(graph, x, y, None, [x.size], 1, _options("varpro"))
    _assert_failed_honestly(FitResult.model_validate_json(raw))


def test_a_nan_statistic_with_success_is_refused() -> None:
    wire = json.loads(_core.fit_arrays(_GRAPH, _X, _Y, None, [_X.size], 1, _options()))
    wire["success"] = True
    with pytest.raises(ValidationError, match="chi2 is not finite but success is True"):
        FitResult.model_validate(wire)


def test_a_nan_point_with_a_finite_chi2_is_still_refused() -> None:
    wire = json.loads(_core.fit_arrays(_GRAPH, _X, _Y, None, [_X.size], 1, _options()))
    wire["chi2"] = 1.0
    with pytest.raises(ValidationError, match="non-finite"):
        FitResult.model_validate(wire)


def test_missing_statistics_are_null_and_named() -> None:
    nan = math.nan
    result = FitResult(
        chi2=nan,
        reduced_chi2=nan,
        aic=nan,
        bic=nan,
        rss=2.0,
        r_squared=0.5,
        noise_model="known_sigma",
    )
    written = json.loads(result.model_dump_json())
    assert written["diagnostics_unavailable"] == ["chi2", "reduced_chi2", "aic", "bic"]
    for name in written["diagnostics_unavailable"]:
        assert written[name] is None
    assert written["rss"] == 2.0
    assert FitResult.model_validate(written).diagnostics_unavailable == [
        "chi2",
        "reduced_chi2",
        "aic",
        "bic",
    ]


def test_a_complete_result_does_not_name_any() -> None:
    result = FitResult(chi2=1.0, noise_model="scale_from_residuals", rss=1.0)
    assert result.diagnostics_unavailable == []
    assert "diagnostics_unavailable" not in json.loads(result.model_dump_json())


def test_a_wrong_list_is_not_believed() -> None:
    result = FitResult(
        chi2=1.0,
        noise_model="scale_from_residuals",
        rss=1.0,
        diagnostics_unavailable=["chi2"],
    )
    assert result.diagnostics_unavailable == []
