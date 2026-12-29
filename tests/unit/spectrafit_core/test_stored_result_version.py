"""How a stored result is read, by its ``schema_version``.

``0.2`` is what the engine writes. A ``0.1`` result has the present meaning when it
carries ``noise_model`` and an older one when it does not: that one is read with a
warning and keeps its version. Every other version is refused.
"""

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Callable
from typing import Any

import pytest
from pydantic import ValidationError
from spectrafit_core import FitResult
from spectrafit_core.result import result_from_json
from spectrafit_core.wire import RESULT_SCHEMA_VERSION

Json = dict[str, Any]
Reader = Callable[[Json], FitResult]

READERS: dict[str, Reader] = {
    "model_validate": FitResult.model_validate,
    "model_validate_json": lambda wire: FitResult.model_validate_json(json.dumps(wire)),
    "result_from_json": lambda wire: result_from_json(json.dumps(wire)),
}
OLD: Json = {
    "schema_version": "0.1",
    "parameters": {},
    "covariance": None,
    "chi2": 0.09227,
    "reduced_chi2": 0.001963,
    "r_squared": 0.99,
    "dof": 47,
    "aic": 6.09,
    "bic": 11.83,
    "n_iter": 5,
    "success": True,
    "message": "converged",
    "best_fit": [],
    "residuals": [],
    "init_fit": [],
    "components": {},
}
KEPT = ("chi2", "reduced_chi2", "aic", "bic")


@pytest.fixture(params=READERS.values(), ids=READERS.keys())
def read(request: pytest.FixtureRequest) -> Reader:
    return request.param


def _without(wire: Json, *names: str) -> Json:
    return {k: v for k, v in wire.items() if k not in names}


def _read_silently(read: Reader, wire: Json) -> FitResult:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return read(wire)


@pytest.mark.parametrize("noise_model", ["known_sigma", None])
def test_a_present_result_is_read_as_is(read: Reader, noise_model: str | None) -> None:
    wire = {**OLD, "schema_version": "0.2", "noise_model": noise_model, "rss": 0.5}
    result = _read_silently(read, wire)
    assert result.schema_version == RESULT_SCHEMA_VERSION == "0.2"
    assert [getattr(result, n) for n in KEPT] == [OLD[n] for n in KEPT]


def test_a_development_result_is_read_as_is_and_keeps_its_version(read: Reader) -> None:
    result = _read_silently(read, {**OLD, "noise_model": "known_sigma"})
    assert result.schema_version == "0.1"
    assert result.noise_model == "known_sigma"
    assert math.isnan(result.rss)


@pytest.mark.parametrize(
    "wire",
    [OLD, {**OLD, "noise_model": None}, _without(OLD, "schema_version")],
    ids=["no-noise-model", "null-noise-model", "no-version"],
)
def test_an_old_result_is_read_with_a_warning_and_stays_recognisable(
    read: Reader,
    wire: Json,
) -> None:
    with pytest.warns(UserWarning, match="unweighted residual sum of squares") as caught:
        result = read(wire)
    assert len(caught) == 1
    assert caught[0].filename == __file__
    text = str(caught[0].message)
    for part in (
        "reduced_chi2",
        "aic",
        "bic",
        "varpro",
        "'auto' where it chose varpro",
        "does not record",
        "Fit the data",
    ):
        assert part in text, part
    assert result.schema_version == "0.1"
    assert [getattr(result, n) for n in KEPT] == [OLD[n] for n in KEPT]
    assert result.rss == OLD["chi2"]
    assert result.noise_model is None

    for again in (
        result.model_dump(),
        result.model_dump(exclude_unset=True),
        result.model_dump(exclude_defaults=True),
        json.loads(result.model_dump_json()),
    ):
        assert again["schema_version"] == "0.1"
        with pytest.warns(UserWarning, match="unweighted residual sum of squares"):
            assert read(again).model_dump() == result.model_dump()


def test_an_old_failed_result_is_read_with_a_warning(read: Reader) -> None:
    wire = {**OLD, "chi2": None, "success": False}
    with pytest.warns(UserWarning, match="unweighted residual sum of squares"):
        result = read(wire)
    assert math.isnan(result.chi2)
    assert math.isnan(result.rss)


@pytest.mark.parametrize("version", ["0.3", "0.10", "1", "", "0.1 "])
def test_an_unknown_version_is_refused(read: Reader, version: str) -> None:
    wire = {**OLD, "schema_version": version, "noise_model": "known_sigma"}
    with pytest.raises(ValidationError) as info:
        read(wire)
    assert isinstance(info.value, ValueError)
    text = str(info.value)
    assert f"unsupported schema_version '{version}' of the result" in text
    assert "supported are 0.1, 0.2" in text
    assert "spectrafit-core that wrote it" in text


@pytest.mark.parametrize("version", [None, 0.1, 0.2, 2, ["0.2"]])
def test_a_version_that_is_not_a_string_is_refused_with_the_same_advice(
    read: Reader,
    version: object,
) -> None:
    wire = {**OLD, "schema_version": version, "noise_model": "known_sigma"}
    with pytest.raises(ValidationError) as info:
        read(wire)
    text = str(info.value)
    assert f"the schema_version of the result must be a string, not {version!r}" in text
    assert "supported are 0.1, 0.2" in text
    assert "spectrafit-core that wrote it" in text


def test_a_result_without_version_but_with_noise_model_is_a_present_one(read: Reader) -> None:
    wire = {**_without(OLD, "schema_version"), "noise_model": "known_sigma"}
    assert _read_silently(read, wire).schema_version == "0.2"


def test_an_empty_or_partial_result_can_be_built() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert FitResult().schema_version == "0.2"
        assert FitResult(condition_number=12.5).schema_version == "0.2"
        assert FitResult(schema_version="0.2", chi2=1.0).chi2 == 1.0
        assert FitResult(chi2=1.0, noise_model="known_sigma").schema_version == "0.2"
