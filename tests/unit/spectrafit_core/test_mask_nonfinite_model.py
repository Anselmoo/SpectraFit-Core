"""A model that is not finite at a masked x: the masked fit is the deleted fit.

``power_law_offset`` is NaN where ``x + offset <= 0``. With those points masked
the fit equals the fit of the deleted data (every scalar, the parameters, the
covariance, derived quantities), the per-point arrays keep every point and
hold NaN (``null`` in JSON) at the masked points where the model is not
defined, and the result round-trips. With the request mask a non-finite
value at a used point is refused; a payload without an echoed mask and
without the request mask accepts at most one per masked point, and none in a
result of an unmasked request. The array
entry points report a wrong ``sigma`` or ``mask`` length as a typed error that
names the dataset.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from pydantic import ValidationError
from spectrafit_core import FitGraph, FitOptions, FitResult, MeasurementData, _core, fit, fit_fast
from spectrafit_core.batch import fit_batch
from spectrafit_core.compose import compose, gaussian, logarithmic, power_law_offset
from spectrafit_core.exceptions import SpecificationError
from spectrafit_core.multistart import fit_multistart
from spectrafit_core.result import DatasetSlice, result_from_json

N = 121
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
SOLVERS = ["lm", "trf", "irls", "global", "auto"]


def _graph(*, peak: bool = False) -> FitGraph:
    nodes = [power_law_offset("p", amplitude=1.8, offset=0.12, shape=1.4)]
    if peak:
        nodes.append(gaussian("g", amplitude=0.4, center=2.9, sigma=0.35))
    return compose(nodes).build()


def _xy(*, peak: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.linspace(-1.0, 5.0, N)
    rng = np.random.default_rng(5207)
    u = x + 0.1
    safe = np.where(u > 0, u, 1.0)
    y = 2.0 * safe ** (-1.0 / 1.5) + 0.01 * rng.standard_normal(N)
    if peak:
        y += 0.5 * np.exp(-((x - 3.0) ** 2) / (2.0 * 0.3**2))
    y[u <= 0] = 0.0  # finite placeholders where the model is not defined
    return x, y, x <= 0.05


def _masked(*, peak: bool = False) -> tuple[MeasurementData, MeasurementData, np.ndarray]:
    x, y, mask = _xy(peak=peak)
    full = MeasurementData(x=x.tolist(), y=y.tolist(), mask=mask.tolist())
    deleted = MeasurementData(x=x[~mask].tolist(), y=y[~mask].tolist())
    return full, deleted, mask


def _scalars(result: FitResult) -> str:
    return json.dumps(result.model_dump(exclude=_PER_POINT), sort_keys=True)


def _options(solver: str) -> FitOptions:
    return FitOptions(
        solver=solver,
        max_iterations=30 if solver == "global" else 300,
        seed=42 if solver == "global" else None,
    )


@pytest.mark.parametrize("solver", SOLVERS)
def test_masked_equals_deleted_when_the_model_is_not_finite_there(solver: str) -> None:
    full, deleted, mask = _masked()
    m = fit(_graph(), full, _options(solver))
    d = fit(_graph(), deleted, _options(solver))
    assert d.success
    assert _scalars(m) == _scalars(d)
    assert m.parameters == d.parameters
    assert m.covariance == d.covariance
    assert m.derived == d.derived
    assert (m.n_points, m.n_points_used) == (N, int((~mask).sum()))
    best = np.asarray(m.best_fit)
    assert best.dtype == np.float64
    assert np.array_equal(best[~mask], np.asarray(d.best_fit))
    assert np.array_equal(np.asarray(m.residuals)[~mask], np.asarray(d.residuals))
    undefined = np.asarray(full.x)[:, 0] + m.parameters["p.offset"].value <= 0.0
    assert undefined.any()
    assert np.array_equal(~np.isfinite(best), undefined)
    assert np.array_equal(~np.isfinite(np.asarray(m.components["p"])), undefined)


def test_derived_and_component_sums_with_a_peak() -> None:
    full, deleted, _ = _masked(peak=True)
    m = fit(_graph(peak=True), full)
    d = fit(_graph(peak=True), deleted)
    assert _scalars(m) == _scalars(d)
    assert set(m.derived) == {"g.area", "g.fwhm", "g.height"}
    best = np.asarray(m.best_fit)
    total = np.asarray(m.components["p"]) + np.asarray(m.components["g"])
    finite = np.isfinite(best)
    assert not finite.all()
    assert np.isfinite(np.asarray(m.components["g"])).all()
    np.testing.assert_allclose(total[finite], best[finite], rtol=1e-12, atol=1e-12)


def test_round_trip_keeps_the_nulls() -> None:
    full, _, mask = _masked()
    m = fit(_graph(), full)
    text = m.model_dump_json()
    wire = json.loads(text)
    nulls = [i for i, v in enumerate(wire["best_fit"]) if v is None]
    assert nulls
    assert all(mask[i] for i in nulls)
    # NaN != NaN, so compare the JSON text, not the models.
    assert FitResult.model_validate_json(text).model_dump_json() == text
    assert result_from_json(text, mask.tolist()).model_dump_json() == text


def test_entry_points_accept_the_masked_nulls() -> None:
    full, _, mask = _masked()
    reference = fit(_graph(), full)
    fast, best = fit_fast(_graph(), full)
    assert fast.chi2 == reference.chi2
    np.testing.assert_array_equal(best, np.asarray(reference.best_fit))
    assert not np.isfinite(best[mask]).all()
    x, y, _ = _xy()
    plain = MeasurementData(x=x[~mask].tolist(), y=y[~mask].tolist())
    items = fit_batch(_graph(), [plain, full])
    assert isinstance(items[0], FitResult)
    assert np.isfinite(items[0].best_fit).all()
    assert isinstance(items[1], FitResult)
    assert items[1].chi2 == reference.chi2
    multi = fit_multistart(_graph(), np.array([[1.8, 0.12, 1.4]]), full)
    row = multi.rows[0]
    assert isinstance(row, FitResult)
    assert row.chi2 == reference.chi2


def _raw(*, masked: bool = True) -> tuple[str, np.ndarray]:
    x, y, mask = _xy()
    if not masked:
        x, y = x[~mask], y[~mask]
    raw = _core.fit_arrays(
        _graph().model_dump_json(),
        x,
        y,
        None,
        [x.size],
        1,
        FitOptions().model_dump_json(),
        mask=mask if masked else None,
    )
    return raw, mask


def test_with_the_request_mask_a_null_at_a_used_point_is_refused() -> None:
    raw, mask = _raw()
    assert not math.isfinite(result_from_json(raw, mask.tolist()).best_fit[0])
    used = int(np.flatnonzero(~mask)[0])
    for key in ("best_fit", "residuals", "init_fit"):
        wire = json.loads(raw)
        wire[key][used] = None
        with pytest.raises(ValidationError, match=rf"{key}\[{used}\] is not finite"):
            result_from_json(json.dumps(wire), mask.tolist())
    wire = json.loads(raw)
    wire["components"]["p"][used] = None
    with pytest.raises(ValidationError, match=rf"components\['p'\]\[{used}\] is not finite"):
        result_from_json(json.dumps(wire), mask.tolist())


def test_without_any_mask_nulls_are_bounded_by_the_masked_count() -> None:
    raw, mask = _raw()
    result = FitResult.model_validate_json(raw)
    assert result.n_points_used == int((~mask).sum())
    n_masked = int(mask.sum())
    wire = json.loads(raw)
    # A payload written before the engine echoed the mask.
    del wire["mask"]
    n_null = sum(v is None for v in wire["best_fit"])
    assert 0 < n_null < n_masked
    used = np.flatnonzero(~mask)
    for i in used[: n_masked - n_null + 1]:
        wire["best_fit"][int(i)] = None
    with pytest.raises(ValidationError, match=rf"but only {n_masked} masked points"):
        FitResult.model_validate(wire)


def test_a_null_in_an_unmasked_result_is_refused() -> None:
    raw, _ = _raw(masked=False)
    wire = json.loads(raw)
    assert wire["n_points_used"] == wire["n_points"] == len(wire["best_fit"])
    assert "mask" not in wire
    wire["best_fit"][3] = None
    with pytest.raises(ValidationError, match=r"best_fit\[3\] is not finite"):
        FitResult.model_validate(wire)
    with pytest.raises(ValidationError, match=r"best_fit\[3\] is not finite"):
        result_from_json(json.dumps(wire), None)
    # A payload written before every result carried the counts.
    del wire["n_points"], wire["n_points_used"]
    with pytest.raises(ValidationError, match=r"best_fit\[3\] is not finite"):
        FitResult.model_validate(wire)


def test_request_mask_must_match_the_counts() -> None:
    raw, mask = _raw()
    wire = json.loads(raw)
    wire["residuals"] = wire["residuals"][:-1]
    with pytest.raises(ValidationError, match=rf"residuals has {N - 1} values but mask has {N}"):
        result_from_json(json.dumps(wire), mask.tolist())
    other = mask.copy()
    other[-1] = True
    with pytest.raises(ValidationError, match="does not match"):
        result_from_json(raw, other.tolist())
    # A mask that leaves out no point is no mask.
    plain, _ = _raw(masked=False)
    n = len(json.loads(plain)["best_fit"])
    assert np.isfinite(result_from_json(plain, [False] * n).best_fit).all()


def test_python_built_result_refuses_nan_at_a_used_point() -> None:
    with pytest.raises(ValidationError, match=r"best_fit\[1\] is not finite"):
        FitResult(best_fit=[1.0, math.nan])
    ok = FitResult(best_fit=[math.nan, 1.0], n_points=2, n_points_used=1)
    assert math.isnan(ok.best_fit[0])
    with pytest.raises(ValidationError, match="but only 1 masked points"):
        FitResult(best_fit=[math.nan, math.nan], n_points=2, n_points_used=1)
    # Finite values whose sum overflows are still finite values.
    assert FitResult(best_fit=[1e308, 1e308]).best_fit == [1e308, 1e308]
    # Only `null` is read as NaN; other invalid entries stay a validation error.
    with pytest.raises(ValidationError, match="valid number"):
        FitResult.model_validate_json('{"best_fit": [1.0, "x"]}')


def test_slices_are_checked_per_dataset() -> None:
    x, y, mask = _xy()
    full = MeasurementData(x=x.tolist(), y=y.tolist(), mask=mask.tolist())
    plain = MeasurementData(x=x[~mask].tolist(), y=y[~mask].tolist())
    m = fit(_graph(), [plain, full])
    assert m.dataset_slices is not None
    first, second = m.dataset_slices
    assert np.isfinite(first.best_fit).all()
    assert not np.isfinite(second.best_fit).all()
    flat = [False] * len(plain.y) + mask.tolist()
    text = m.model_dump_json()
    assert result_from_json(text, flat).model_dump_json() == text
    used = int(np.flatnonzero(~mask)[0])
    wire = json.loads(text)
    wire["dataset_slices"][1]["residuals"][used] = None
    # The slice carries its own mask, so the slice itself refuses the null.
    slice_error = rf"dataset_slices\.1\s+Value error, residuals\[{used}\] is not finite"
    with pytest.raises(ValidationError, match=slice_error):
        result_from_json(json.dumps(wire), flat)
    wire = json.loads(text)
    wire["dataset_slices"][0]["best_fit"][0] = None
    with pytest.raises(ValidationError, match=r"best_fit\[0\] is not finite"):
        FitResult.model_validate(wire)
    wire = json.loads(text)
    wire["dataset_slices"][1]["n_points"] = N - 1
    with pytest.raises(ValidationError, match=rf"does not match n_points={N - 1}"):
        result_from_json(json.dumps(wire), flat)
    # Without the echoed masks the request mask still checks the cover.
    del wire["mask"]
    for piece in wire["dataset_slices"]:
        del piece["mask"]
    with pytest.raises(ValidationError, match="do not cover the mask"):
        result_from_json(json.dumps(wire), flat)
    with pytest.raises(ValidationError, match=r"best_fit\[1\] is not finite"):
        DatasetSlice(n_points=2, best_fit=[1.0, math.nan], residuals=[0.0, 0.0], chi2=0.0)


def test_array_path_length_errors_are_typed() -> None:
    x = np.linspace(0.0, 1.0, 20)
    y = np.ones(20)
    args = (_graph().model_dump_json(), x, y)
    tail = ([10, 10], 1, FitOptions().model_dump_json())
    with pytest.raises(SpecificationError, match=r"dataset 1: sigma has 5 entries, expected 10"):
        _core.fit_arrays(*args, np.ones(15), *tail)
    with pytest.raises(SpecificationError, match=r"dataset 1: sigma has 15 entries, expected 10"):
        _core.fit_arrays(*args, np.ones(25), *tail)
    with pytest.raises(SpecificationError, match=r"dataset 0: mask has 4 entries, expected 10"):
        _core.fit_arrays(*args, None, *tail, mask=np.zeros(4, dtype=bool))
    with pytest.raises(SpecificationError, match=r"dataset 0: sigma has 3 entries"):
        _core.fit_arrays_numpy(*args, np.ones(3), *tail)
    with pytest.raises(SpecificationError, match=r"dataset 1: mask has 2 entries, expected 10"):
        _core.fit_arrays_batch(*args, None, *tail, mask=np.zeros(12, dtype=bool))
    starts = np.array([[1.8, 0.12, 1.4]])
    with pytest.raises(SpecificationError, match=r"dataset 1: sigma has 9 entries, expected 10"):
        _core.fit_multistart_arrays(args[0], starts, x, y, np.ones(19), *tail)


@pytest.mark.parametrize("n_datasets", [1, 2, 5])
@pytest.mark.parametrize("solver", ["irls", "irls:bisquare", "irls:cauchy"])
def test_irls_fails_like_lm_where_the_model_is_not_finite(solver: str, n_datasets: int) -> None:
    """A model without a value at used points ends `irls` as it ends `lm`, for any number of points."""
    x = np.array([-1.0, *np.arange(12)[1:] * 0.5 - 0.8])
    y = 1.0 + 0.1 * np.random.default_rng(3).standard_normal(x.size)
    data = [MeasurementData(x=x.tolist(), y=y.tolist())] * n_datasets
    graph = compose([logarithmic("a", amplitude=1e10, x_off=1.0)]).build()
    robust, plain = (fit(graph, data, FitOptions(solver=name)) for name in (solver, "lm"))
    assert not robust.success
    assert robust.termination == plain.termination == "numerical_error"
    assert {k: p.value for k, p in robust.parameters.items()} == {
        "a.amplitude": 1e10,
        "a.x_off": 1.0,
    }
    assert all(p.stderr is None for p in robust.parameters.values())
