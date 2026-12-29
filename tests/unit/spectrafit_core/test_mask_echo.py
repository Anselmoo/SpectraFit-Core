"""The result echoes the request mask, so a stored result validates exactly.

A request that masks at least one point gets its mask back in
``FitResult.mask`` (flat over the datasets in order, ``False`` for a dataset
without a mask) and in every ``DatasetSlice.mask``, on every solver path and
through ``fit_fast``, ``fit_batch`` and ``fit_multistart``. A request without a
mask, or with an all-``False`` mask, gets none and its JSON is unchanged. A
reload without an external mask then refuses a ``null`` at an unmasked index,
naming field and index, and accepts ``null`` at the masked ones; a passed mask
that differs from the echoed one is an error.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from pydantic import ValidationError
from spectrafit_core import FitGraph, FitOptions, FitResult, MeasurementData, _core, fit, fit_fast
from spectrafit_core.batch import fit_batch
from spectrafit_core.compose import compose, gaussian
from spectrafit_core.multistart import fit_multistart
from spectrafit_core.result import DatasetSlice, result_from_json

N = 80
SOLVERS = [
    "lm",
    "lm-legacy",
    "trf",
    "geodesic",
    "dogleg",
    "newton-cg",
    "irls:huber",
    "global",
    "varpro",
    "auto",
]
# Asymmetric: reversing or negating it gives a different mask.
MASK = np.isin(np.arange(N), [0, 1, 2, 17, 61])


def _graph() -> FitGraph:
    return compose([gaussian("g", amplitude=2.5, center=0.2, sigma=0.9)]).build()


def _data(mask: np.ndarray | None = None, seed: int = 0) -> MeasurementData:
    x = np.linspace(-4.0, 4.0, N)
    rng = np.random.default_rng(seed)
    y = 3.0 * np.exp(-((x - 0.4) ** 2) / (2.0 * 0.7**2)) + 0.02 * rng.standard_normal(N)
    return MeasurementData(
        x=x.tolist(),
        y=y.tolist(),
        mask=None if mask is None else mask.tolist(),
    )


def _options(solver: str) -> FitOptions:
    return FitOptions(
        solver=solver,
        max_iterations=25 if solver == "global" else 200,
        seed=42 if solver == "global" else None,
    )


def _raw(data: MeasurementData | list[MeasurementData], solver: str = "lm") -> str:
    items = data if isinstance(data, list) else [data]
    payload = "[" + ",".join(d.model_dump_json() for d in items) + "]"
    return _core.fit(_graph().model_dump_json(), payload, _options(solver).model_dump_json())


@pytest.mark.parametrize("solver", SOLVERS)
def test_every_solver_echoes_a_mask_and_only_a_mask(solver: str) -> None:
    masked = fit(_graph(), _data(MASK), _options(solver))
    assert masked.mask == MASK.tolist()
    wire = json.loads(_raw(_data(MASK), solver))
    assert wire["mask"] == MASK.tolist()
    for mask in (None, np.zeros(N, dtype=bool)):
        plain = fit(_graph(), _data(mask), _options(solver))
        assert plain.mask is None
        assert "mask" not in json.loads(_raw(_data(mask), solver))


def test_unmasked_and_all_false_results_serialise_identically() -> None:
    assert _raw(_data()) == _raw(_data(np.zeros(N, dtype=bool)))


def test_reload_without_an_external_mask_is_exact() -> None:
    text = _raw(_data(MASK))
    wire = json.loads(text)
    masked = np.flatnonzero(MASK)
    used = np.flatnonzero(~MASK)
    # Nulls at every masked point are accepted, in every per-point array.
    for key in ("best_fit", "residuals", "init_fit"):
        for i in masked:
            wire[key][int(i)] = None
    for i in masked:
        wire["components"]["g"][int(i)] = None
    result = FitResult.model_validate(wire)
    assert np.isnan(np.asarray(result.best_fit)[MASK]).all()
    # One null at a used point is refused, even with masked points to spare.
    for key in ("best_fit", "residuals", "init_fit"):
        bad = json.loads(text)
        bad[key][int(used[0])] = None
        with pytest.raises(ValidationError, match=rf"{key}\[{int(used[0])}\] is not finite"):
            FitResult.model_validate_json(json.dumps(bad))
    bad = json.loads(text)
    bad["components"]["g"][int(used[-1])] = None
    with pytest.raises(ValidationError, match=rf"components\['g'\]\[{int(used[-1])}\]"):
        FitResult.model_validate(bad)


def test_external_mask_must_equal_the_echoed_one() -> None:
    text = _raw(_data(MASK))
    assert result_from_json(text).mask == MASK.tolist()
    assert result_from_json(text, MASK.tolist()).mask == MASK.tolist()
    other = MASK.copy()
    other[40] = True
    with pytest.raises(ValidationError, match=r"differ first at index 40 \(passed True"):
        result_from_json(text, other.tolist())
    with pytest.raises(ValidationError, match=r"differ first at index 0 \(passed False"):
        result_from_json(text, [False] * N)
    with pytest.raises(ValidationError, match=rf"has {N - 1} entries, the result's mask {N}"):
        result_from_json(text, MASK.tolist()[:-1])
    # A result without an echo is checked against the passed mask alone.
    old = json.loads(text)
    del old["mask"]
    used = int(np.flatnonzero(~MASK)[0])
    old["best_fit"][used] = None
    with pytest.raises(ValidationError, match=rf"best_fit\[{used}\] is not finite"):
        result_from_json(json.dumps(old), MASK.tolist())
    # No echo and an all-False passed mask: a result of an unmasked request.
    plain = _raw(_data())
    assert result_from_json(plain, [False] * N).mask is None


def test_echoed_mask_must_match_the_counts() -> None:
    wire = json.loads(_raw(_data(MASK)))
    wire["mask"] = wire["mask"][:-1]
    with pytest.raises(ValidationError, match=r"does not match n_points="):
        FitResult.model_validate(wire)
    with pytest.raises(ValidationError, match=r"does not match n_points="):
        FitResult(best_fit=[1.0, 2.0], mask=[True, False])


def test_multi_dataset_mask_is_flat_and_per_slice() -> None:
    second = np.isin(np.arange(N), [3, 70])
    data = [_data(seed=1), _data(second, seed=2), _data(np.zeros(N, dtype=bool), seed=3)]
    flat = [False] * N + second.tolist() + [False] * N
    for solver in ("lm", "varpro", "global", "irls:huber"):
        result = fit(_graph(), data, _options(solver))
        assert result.mask == flat
        assert result.dataset_slices is not None
        assert [s.mask for s in result.dataset_slices] == [
            [False] * N,
            second.tolist(),
            [False] * N,
        ]
    text = _raw(data)
    assert result_from_json(text).mask == flat
    assert result_from_json(text, flat).mask == flat
    # A null in a slice: accepted at its masked point, refused at a used one.
    wire = json.loads(text)
    wire["dataset_slices"][1]["best_fit"][3] = None
    assert FitResult.model_validate(wire).dataset_slices is not None
    wire["dataset_slices"][1]["residuals"][4] = None
    with pytest.raises(ValidationError, match=r"residuals\[4\] is not finite"):
        FitResult.model_validate(wire)
    # Slice masks must be their part of the result mask.
    wire = json.loads(text)
    wire["dataset_slices"][0]["mask"][5] = True
    wire["dataset_slices"][0]["n_points_used"] = N - 1
    with pytest.raises(ValidationError, match=r"dataset_slices\[0\]\.mask is not its part"):
        FitResult.model_validate(wire)
    wire = json.loads(text)
    del wire["dataset_slices"][2]["mask"]
    with pytest.raises(ValidationError, match=r"dataset_slices\[2\]\.mask is not its part"):
        FitResult.model_validate(wire)
    wire = json.loads(text)
    del wire["mask"]
    with pytest.raises(ValidationError, match=r"dataset_slices\[0\] carries a mask"):
        FitResult.model_validate(wire)
    # A payload without any echo: the passed mask checks the slices.
    for piece in wire["dataset_slices"]:
        del piece["mask"]
    wire["dataset_slices"][1]["residuals"][70] = None
    assert result_from_json(json.dumps(wire), flat).mask is None
    wire["dataset_slices"][1]["residuals"][71] = None
    with pytest.raises(ValidationError, match=r"dataset_slices\[1\]\.residuals\[71\]"):
        result_from_json(json.dumps(wire), flat)


def test_slice_with_a_mask_is_exact_on_its_own() -> None:
    ok = DatasetSlice(
        n_points=3,
        n_points_used=2,
        mask=[False, True, False],
        best_fit=[1.0, float("nan"), 1.0],
        residuals=[0.0, float("nan"), 0.0],
        chi2=0.0,
    )
    assert ok.mask == [False, True, False]
    with pytest.raises(ValidationError, match=r"best_fit\[0\] is not finite"):
        DatasetSlice(
            n_points=3,
            n_points_used=2,
            mask=[False, True, False],
            best_fit=[float("nan"), 1.0, 1.0],
            residuals=[0.0, 0.0, 0.0],
            chi2=0.0,
        )
    with pytest.raises(ValidationError, match=r"does not match n_points=3, n_points_used=3"):
        DatasetSlice(
            n_points=3,
            n_points_used=3,
            mask=[False, True, False],
            best_fit=[1.0, 1.0, 1.0],
            residuals=[0.0, 0.0, 0.0],
            chi2=0.0,
        )


def test_fast_batch_and_multistart_echo_the_mask() -> None:
    fast, _ = fit_fast(_graph(), _data(MASK))
    assert fast.mask == MASK.tolist()
    plain_fast, _ = fit_fast(_graph(), _data(np.zeros(N, dtype=bool)))
    assert plain_fast.mask is None
    items = fit_batch(_graph(), [_data(MASK), _data(np.zeros(N, dtype=bool)), _data()])
    masks = [item.mask if isinstance(item, FitResult) else "error" for item in items]
    assert masks == [MASK.tolist(), None, None]
    starts = np.array([[2.5, 0.2, 0.9], [3.0, 0.4, 0.7]])
    multi = fit_multistart(_graph(), starts, _data(MASK))
    rows = [row.mask if isinstance(row, FitResult) else "error" for row in multi.rows]
    assert rows == [MASK.tolist(), MASK.tolist()]
