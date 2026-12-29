"""``FitResult.residual_variance``: the noise variance of a fit without given errors."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from spectrafit_core import FitGraph, FitOptions, FitResult, MeasurementData, _core, fit

_NIST = Path(__file__).parents[3] / "crates/spectrafit-solver/tests/fixtures"
_MISRA1A_RESIDUAL_SD = 1.0187876330e-01
"""Certified residual standard deviation of NIST StRD Misra1a."""

_SOLVERS = (
    "lm",
    "lm-legacy",
    "trf",
    "geodesic",
    "dogleg",
    "newton-cg",
    "auto",
    "varpro",
    "irls:huber",
)


def _graph(**fixed: float) -> FitGraph:
    start = {"amplitude": 2.0, "center": 0.2, "sigma": 1.2}
    parameters = {
        name: {"value": fixed.get(name, value), "vary": name not in fixed}
        for name, value in start.items()
    }
    node = {"id": "g", "model_type": "gaussian", "parameters": parameters}
    return FitGraph.model_validate({"nodes": [node], "expr_edges": []})


def _data(n: int, sigma: float | None = None, seed: int = 3) -> MeasurementData:
    x = np.linspace(-4.0, 4.0, n)
    noise = 0.05 * np.random.default_rng(seed).standard_normal(n)
    y = 2.1 * np.exp(-0.5 * x**2) + noise
    errors = None if sigma is None else [sigma] * n
    return MeasurementData(x=[[v] for v in x], y=y.tolist(), sigma=errors)


@pytest.mark.parametrize("solver", _SOLVERS)
def test_without_errors_it_is_rss_over_the_spare_points(solver: str) -> None:
    result = fit(_graph(), [_data(40)], FitOptions(solver=solver))
    assert result.noise_model == "scale_from_residuals"
    assert result.residual_variance == result.rss / 37
    assert result.residual_variance == result.reduced_chi2
    assert result.residual_variance == pytest.approx(0.05**2, rel=0.6)


@pytest.mark.parametrize("solver", _SOLVERS)
def test_with_errors_there_is_none(solver: str) -> None:
    result = fit(_graph(), [_data(40, sigma=0.05)], FitOptions(solver=solver))
    assert result.residual_variance is None


@pytest.mark.parametrize("solver", ["lm", "varpro"])
@pytest.mark.parametrize("sigma", [None, 0.05])
def test_the_engine_always_writes_the_key(solver: str, sigma: float | None) -> None:
    text = _core.fit(
        _graph().model_dump_json(),
        json.dumps([_data(40, sigma=sigma).model_dump(mode="json")]),
        FitOptions(solver=solver).model_dump_json(),
    )
    assert (json.loads(text)["residual_variance"] is None) == (sigma is not None)


@pytest.mark.parametrize("solver", ["lm", "irls:huber"])
def test_with_errors_on_some_datasets_there_is_none(solver: str) -> None:
    data = [_data(40, sigma=0.05), _data(40, seed=4)]
    result = fit(_graph(), data, FitOptions(solver=solver))
    assert result.noise_model == "partial_sigma_scaled"
    assert result.residual_variance is None


def test_a_noise_level_per_dataset_keeps_the_pooled_value() -> None:
    data = [_data(40), _data(30, seed=4)]
    result = fit(_graph(), data, FitOptions(solver="lm", noise_scale="per_dataset"))
    assert result.noise_model == "scale_per_dataset"
    assert result.residual_variance == result.rss / 67


@pytest.mark.parametrize(("n", "spare"), [(2, 0), (3, 0), (4, 1), (5, 2)])
def test_without_a_spare_point_there_is_none(n: int, spare: int) -> None:
    result = fit(_graph(), [_data(n)], FitOptions(solver="lm"))
    assert result.dof == max(spare, 1)
    assert result.residual_variance == (result.rss / spare if spare else None)


def test_a_fixed_parameter_and_a_masked_point_do_not_count() -> None:
    data = _data(40)
    data = data.model_copy(update={"mask": [i < 4 for i in range(40)]})
    result = fit(_graph(sigma=1.0), [data], FitOptions(solver="lm"))
    assert result.residual_variance == result.rss / (36 - 2)


def test_its_root_is_the_certified_residual_standard_deviation() -> None:
    cases = json.loads((_NIST / "nist_strd_regression.json").read_text())["cases"]
    case = next(c for c in cases if c["name"] == "Misra1a" and c["start"] == "START2")
    data = MeasurementData(x=[[v] for v in case["x"]], y=case["y"])
    result = fit(FitGraph.model_validate(case["graph"]), [data], FitOptions(solver="lm"))
    assert result.residual_variance is not None
    assert result.residual_variance**0.5 == pytest.approx(_MISRA1A_RESIDUAL_SD, rel=1e-8)


def test_a_result_stored_without_it_reads_as_none() -> None:
    stored = fit(_graph(), [_data(40)], FitOptions(solver="lm")).model_dump(mode="json")
    assert FitResult.model_validate(stored).residual_variance == stored.pop("residual_variance")
    assert FitResult.model_validate(stored).residual_variance is None
