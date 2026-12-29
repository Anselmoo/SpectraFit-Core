"""Data-point mask and input policy through the Python boundary.

A masked fit equals the fit of the deleted data through both entry points (the
array path of ``fit`` and the JSON ``_core.fit``) and through ``fit_batch``;
every result carries ``n_points`` / ``n_points_used``, masked or not; invalid input is a
``SpecificationError`` (Rust) or a validation error (Pydantic) that names the
problem; non-finite values stay an error even at masked points.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from pydantic import ValidationError
from spectrafit_core import (
    FitGraph,
    FitOptions,
    FitResult,
    MeasurementData,
    ResultWarning,
    _core,
    fit,
    fit_fast,
)
from spectrafit_core.batch import fit_batch
from spectrafit_core.compose import compose, gaussian
from spectrafit_core.exceptions import SpecificationError
from spectrafit_core.multistart import fit_multistart

N = 120
_PER_POINT = {
    "best_fit",
    "residuals",
    "init_fit",
    "components",
    "dataset_slices",
    "n_points",
    "n_points_used",
    "mask",
}


def _graph() -> FitGraph:
    return compose([gaussian("g", amplitude=2.5, center=0.2, sigma=0.9)]).build()


def _xy(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    x = np.linspace(-4.0, 4.0, N)
    rng = np.random.default_rng(seed)
    y = 3.0 * np.exp(-((x - 0.4) ** 2) / (2.0 * 0.7**2)) + 0.02 * rng.standard_normal(N)
    return x, y


def _data(mask: np.ndarray | None = None, *, sigma: bool = False) -> MeasurementData:
    x, y = _xy()
    return MeasurementData(
        x=x.tolist(),
        y=y.tolist(),
        sigma=np.full(N, 0.02).tolist() if sigma else None,
        mask=None if mask is None else mask.tolist(),
    )


def _deleted(mask: np.ndarray, *, sigma: bool = False) -> MeasurementData:
    x, y = _xy()
    keep = ~mask
    return MeasurementData(
        x=x[keep].tolist(),
        y=y[keep].tolist(),
        sigma=np.full(int(keep.sum()), 0.02).tolist() if sigma else None,
    )


def _scalars(result: FitResult) -> str:
    return json.dumps(result.model_dump(exclude=_PER_POINT), sort_keys=True)


MASKS = [
    np.arange(N) % 2 == 1,
    np.arange(N) < 30,
    np.isin(np.arange(N), [0, N - 1]),
    np.zeros(N, dtype=bool),
]


@pytest.mark.parametrize("mask", MASKS, ids=["alternating", "head", "ends", "none"])
@pytest.mark.parametrize("sigma", [False, True])
@pytest.mark.parametrize("solver", ["lm", "trf", "varpro", "global", "irls:huber"])
def test_masking_equals_deleting_array_path(mask: np.ndarray, sigma: bool, solver: str) -> None:
    opts = FitOptions(
        solver=solver,
        max_iterations=30 if solver == "global" else 200,
        seed=42 if solver == "global" else None,
    )
    masked = fit(_graph(), _data(mask, sigma=sigma), opts)
    deleted = fit(_graph(), _deleted(mask, sigma=sigma), opts)
    assert _scalars(masked) == _scalars(deleted)
    keep = ~mask
    assert np.array_equal(np.asarray(masked.best_fit)[keep], np.asarray(deleted.best_fit))
    assert np.array_equal(np.asarray(masked.residuals)[keep], np.asarray(deleted.residuals))
    assert len(masked.best_fit) == N
    n_used = int(keep.sum())
    assert (deleted.n_points, deleted.n_points_used) == (n_used, n_used)
    assert deleted.mask is None
    assert masked.n_points == N
    assert masked.n_points_used == n_used
    if not mask.any():
        assert masked.model_dump() == deleted.model_dump()


def test_masking_equals_deleting_json_path() -> None:
    mask = np.arange(N) % 3 == 0
    masked_raw = _core.fit(
        _graph().model_dump_json(),
        _data(mask).model_dump_json(),
        FitOptions().model_dump_json(),
    )
    deleted_raw = _core.fit(
        _graph().model_dump_json(),
        _deleted(mask).model_dump_json(),
        FitOptions().model_dump_json(),
    )
    masked = FitResult.model_validate_json(masked_raw)
    deleted = FitResult.model_validate_json(deleted_raw)
    assert _scalars(masked) == _scalars(deleted)
    assert masked.n_points_used == int((~mask).sum())
    # Same as the array path, bit for bit.
    assert _scalars(fit(_graph(), _data(mask))) == _scalars(masked)


def test_fit_fast_and_batch_and_multistart_honour_the_mask() -> None:
    mask = np.arange(N) >= 90
    reference = fit(_graph(), _data(mask))
    fast, best = fit_fast(_graph(), _data(mask))
    assert fast.chi2 == reference.chi2
    assert np.array_equal(best, np.asarray(reference.best_fit))
    items = fit_batch(_graph(), [_data(mask), _data()])
    assert isinstance(items[0], FitResult)
    assert items[0].chi2 == reference.chi2
    assert isinstance(items[1], FitResult)
    assert (items[1].n_points, items[1].n_points_used) == (N, N)
    assert items[1].mask is None
    assert (items[0].n_points, items[0].n_points_used) == (N, int((~mask).sum()))
    multi = fit_multistart(_graph(), np.array([[2.5, 0.2, 0.9]]), _data(mask))
    row = multi.rows[0]
    assert isinstance(row, FitResult)
    assert row.chi2 == reference.chi2
    assert (row.n_points, row.n_points_used) == (N, int((~mask).sum()))
    plain = fit_multistart(_graph(), np.array([[2.5, 0.2, 0.9], [3.0, 0.4, 0.7]]), _data())
    for plain_row in plain.rows:
        assert isinstance(plain_row, FitResult)
        assert (plain_row.n_points, plain_row.n_points_used) == (N, N)
        assert plain_row.mask is None


def test_multi_dataset_slices_report_used_points() -> None:
    mask = np.arange(N) < 10
    result = fit(_graph(), [_data(mask), _data()])
    assert result.dataset_slices is not None
    first, second = result.dataset_slices
    assert (first.n_points, first.n_points_used) == (N, N - 10)
    assert (second.n_points, second.n_points_used) == (N, N)
    assert result.n_points == 2 * N
    assert len(first.best_fit) == N


def test_nonfinite_at_a_masked_point_is_still_an_error() -> None:
    x, y = _xy()
    y[5] = np.nan
    mask = np.zeros(N, dtype=bool)
    mask[5] = True
    with pytest.raises(ValidationError, match="finite"):
        MeasurementData(x=x.tolist(), y=y.tolist(), mask=mask.tolist())


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("field", ["x", "y", "sigma"])
def test_the_engine_names_a_nonfinite_value_at_a_masked_point(field: str, bad: float) -> None:
    """Masking does not excuse it: the error gives the dataset, the field and the index."""
    x, y = _xy()
    arrays = {"x": np.tile(x, 2), "y": np.tile(y, 2), "sigma": np.full(2 * N, 0.1)}
    arrays[field][N + 5] = bad
    mask = np.zeros(2 * N, dtype=bool)
    mask[N + 5] = True
    with pytest.raises(SpecificationError) as info:
        _core.fit_arrays(
            _graph().model_dump_json(),
            arrays["x"],
            arrays["y"],
            arrays["sigma"],
            [N, N],
            1,
            FitOptions().model_dump_json(),
            mask=mask,
        )
    assert info.value.kind == "non_finite_input"
    assert f"dataset 1: {field}[5] is not finite" in str(info.value)


def test_engine_refuses_nonfinite_with_a_typed_error() -> None:
    """The Rust check names dataset, field and index when Python is bypassed."""
    x, y = _xy()
    y[7] = np.inf
    with pytest.raises(SpecificationError, match=r"dataset 0: y\[7\] is not finite"):
        _core.fit_arrays(
            _graph().model_dump_json(),
            x,
            y,
            None,
            [N],
            1,
            FitOptions().model_dump_json(),
        )
    x, y = _xy()
    sigma = np.full(N, 0.1)
    sigma[3] = -1.0
    with pytest.raises(SpecificationError, match=r"sigma\[3\] is not positive"):
        _core.fit_arrays(
            _graph().model_dump_json(),
            x,
            y,
            sigma,
            [N],
            1,
            FitOptions().model_dump_json(),
        )
    with pytest.raises(SpecificationError, match=r"dataset 0: mask has 119 entries, expected 120"):
        _core.fit_arrays(
            _graph().model_dump_json(),
            x,
            y,
            None,
            [N],
            1,
            FitOptions().model_dump_json(),
            mask=np.zeros(N - 1, dtype=bool),
        )


@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_non_positive_sigma_is_refused_at_used_points_only(bad: float) -> None:
    x, y = _xy()
    sigma = np.full(N, 0.1)
    sigma[4] = bad
    with pytest.raises(ValidationError, match=r"sigma\[4\]"):
        MeasurementData(x=x.tolist(), y=y.tolist(), sigma=sigma.tolist())
    mask = np.zeros(N, dtype=bool)
    mask[4] = True
    data = MeasurementData(x=x.tolist(), y=y.tolist(), sigma=sigma.tolist(), mask=mask.tolist())
    assert fit(_graph(), data).n_points_used == N - 1


def test_mask_validation_messages() -> None:
    x, y = _xy()
    with pytest.raises(ValidationError, match="mask must match"):
        MeasurementData(x=x.tolist(), y=y.tolist(), mask=[False] * (N - 1))
    with pytest.raises(ValidationError, match="every point is masked"):
        MeasurementData(x=x.tolist(), y=y.tolist(), mask=[True] * N)
    with pytest.raises(ValidationError, match='nonfinite="mask"'):
        MeasurementData(x=x.tolist(), y=y.tolist(), nonfinite="mask")


def test_mask_nonfinite_roundtrip_through_the_wire() -> None:
    mask = np.arange(N) < 3
    data = _data(mask)
    wire = json.loads(data.model_dump_json())
    assert wire["mask"][:4] == [True, True, True, False]
    assert wire["nonfinite"] == "error"
    assert MeasurementData.model_validate_json(data.model_dump_json()) == data
    # The engine refuses the reserved policy on the JSON path.
    payload = dict(wire, nonfinite="mask")
    with pytest.raises(SpecificationError, match="nonfinite"):
        _core.fit(_graph().model_dump_json(), json.dumps(payload), FitOptions().model_dump_json())


def test_mask_leaving_n_free_points_warns_dof_clamped() -> None:
    keep = np.isin(np.arange(N), [50, 55, 60])
    result = fit(_graph(), _data(~keep))
    assert result.dof == 1
    assert [w.kind for w in result.warnings] == ["dof_clamped"]
    assert isinstance(result.warnings[0], ResultWarning)
    assert fit(_graph(), _data()).warnings == []
