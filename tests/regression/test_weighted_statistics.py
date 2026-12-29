r"""Which numbers a result reports with and without measurement errors.

With ``sigma`` on every dataset $\chi^2$, reduced $\chi^2$, AIC and BIC are the
weighted statistics. Without it they are those of the snapshot recorded before
the engine had weighted statistics. ``rss`` $= \sum_i (\hat{y}_i - y_i)^2$ is reported in both cases.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from oracles.backends import get_backends
from oracles.cases import CaseSpec, GaussianSpec, materialize
from oracles.nist_strd.misra1a import RSS, START2, X, Y
from spectrafit_core import (
    FitGraph,
    FitOptions,
    FitResult,
    MeasurementData,
    ModelNodeSpec,
    ModelType,
    Parameter,
    compose,
    fit,
    fit_fast,
    linear,
)
from spectrafit_core.multistart import fit_multistart

_FIXTURES = Path(__file__).parents[2] / "crates/spectrafit-solver/tests/fixtures"
_SNAPSHOT = json.loads((_FIXTURES / "unweighted_statistics_snapshot.json").read_text())


def _misra1a(sigma: float | None) -> FitResult:
    graph = FitGraph(
        nodes=[
            ModelNodeSpec(
                id="m1a",
                model_type=ModelType.SATURATING_EXPONENTIAL,
                parameters={
                    "amplitude": Parameter(value=START2["b1"], min=0.0),
                    "rate": Parameter(value=START2["b2"], min=0.0),
                },
            ),
        ],
    )
    data = MeasurementData(
        x=X.tolist(),
        y=Y.tolist(),
        sigma=None if sigma is None else [sigma] * len(Y),
    )
    result = fit(graph, data, FitOptions(solver="lm", max_iterations=2000, tolerance=1e-12))
    assert result.success
    return result


@pytest.mark.parametrize("sigma", [1.0, 0.1, 7.5])
def test_misra1a_with_a_constant_sigma(sigma: float) -> None:
    r"""$\chi^2$ is the certified residual sum of squares over $\sigma^2$."""
    result = _misra1a(sigma)
    assert result.noise_model == "known_sigma"
    assert result.chi2 == pytest.approx(RSS / sigma**2, rel=1e-8)
    assert result.dof == 12
    assert result.reduced_chi2 == result.chi2 / 12
    assert result.aic == result.chi2 + 4
    assert result.bic == pytest.approx(result.chi2 + 2 * math.log(14), rel=1e-14)


@pytest.mark.parametrize("sigma", [None, 1.0, 0.1, 7.5])
def test_rss_does_not_depend_on_sigma(sigma: float | None) -> None:
    """``rss`` and ``r_squared`` follow from the residuals alone."""
    result = _misra1a(sigma)
    rss = float(np.sum((np.array(result.best_fit) - Y) ** 2))
    assert result.rss == pytest.approx(rss, rel=1e-12)
    assert result.rss == pytest.approx(RSS, rel=1e-8)
    total = float(np.sum((Y - Y.mean()) ** 2))
    assert result.r_squared == pytest.approx(1 - rss / total, rel=1e-12)


def _cpu() -> str:
    path = Path("/proc/cpuinfo")
    lines = path.read_text().splitlines() if path.exists() else []
    return next((ln.split(":", 1)[1].strip() for ln in lines if ln.startswith("model name")), "")


def _snapshot(case: dict[str, Any]) -> tuple[FitResult, dict[str, float]]:
    """The fit of today and the recorded statistics."""
    data = [MeasurementData(x=d["x"], y=d["y"]) for d in case["datasets"]]
    graph = FitGraph.model_validate(case["graph"])
    want = {name: struct.unpack(">d", bytes.fromhex(b))[0] for name, b in case["bits"].items()}
    return fit(graph, data, FitOptions(**_SNAPSHOT["options"])), want


@pytest.mark.parametrize("case", _SNAPSHOT["cases"], ids=lambda c: c["name"])
def test_without_sigma_the_statistics_are_those_of_the_snapshot(case: dict[str, Any]) -> None:
    """To a relative 1e-9, on every CPU."""
    result, want = _snapshot(case)
    for name, value in want.items():
        assert getattr(result, name) == pytest.approx(value, rel=1e-9), name
    assert result.noise_model == "scale_from_residuals"
    assert result.rss == result.chi2


@pytest.mark.parametrize("case", _SNAPSHOT["cases"], ids=lambda c: c["name"])
def test_without_sigma_the_statistics_have_the_bits_of_the_snapshot(case: dict[str, Any]) -> None:
    """Bit for bit, on the CPU of the snapshot."""
    here, recorded_on = _cpu(), _SNAPSHOT["host"]
    if here != recorded_on:
        pytest.skip(f"bits not compared: recorded on {recorded_on}, not {here}")
    result, want = _snapshot(case)
    assert {name: getattr(result, name) for name in want} == want


def test_on_another_cpu_only_the_test_of_bits_is_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    """The values are compared there too, and the report says that the bits were not."""
    monkeypatch.setitem(globals(), "_cpu", lambda: "another CPU")
    case = _SNAPSHOT["cases"][0]
    test_without_sigma_the_statistics_are_those_of_the_snapshot(case)
    with pytest.raises(pytest.skip.Exception, match=r"bits not compared: .*, not another CPU"):
        test_without_sigma_the_statistics_have_the_bits_of_the_snapshot(case)


@settings(max_examples=30, deadline=None)
@given(scale=st.floats(min_value=1e-3, max_value=1e3))
def test_scaling_sigma_scales_chi2_only(scale: float) -> None:
    r"""$\sigma \to c\,\sigma$ divides $\chi^2$ by $c^2$ and leaves the fit alone."""
    one, scaled = _misra1a(1.0), _misra1a(scale)
    assert scaled.chi2 * scale**2 == pytest.approx(one.chi2, rel=1e-8)
    assert scaled.rss == pytest.approx(one.rss, rel=1e-8)
    assert scaled.aic - scaled.chi2 == pytest.approx(4, abs=1e-9 * scaled.chi2 + 1e-9)


def _line(slope: float, sigma: list[float] | None) -> MeasurementData:
    return MeasurementData(x=[0, 1, 2, 3], y=[0, slope, 2.2 * slope, 2.9 * slope], sigma=sigma)


@pytest.mark.parametrize("solver", ["lm", "irls"])
@pytest.mark.parametrize("entry", ["fit", "fit_fast", "fit_multistart"])
def test_sigma_on_one_dataset_only_is_reported_as_such(entry: str, solver: str) -> None:
    """Every entry point tells the engine which dataset has none, and names the case."""
    graph = compose([linear("l", slope=1.0, intercept=0.5)]).build()
    data = [_line(1.0, [0.1] * 4), _line(1.1, None)]
    options = FitOptions(solver=solver)
    match entry:
        case "fit":
            result = fit(graph, data, options)
        case "fit_fast":
            result, _ = fit_fast(graph, data, options)
        case _:
            row = fit_multistart(graph, [[0.5, 1.0]], data, options).rows[0]
            assert isinstance(row, FitResult)
            result = row
    assert result.noise_model == "partial_sigma_scaled"
    reference = fit(graph, data, options)
    assert reference.dataset_slices is not None
    first, second = reference.dataset_slices
    assert result.chi2 == pytest.approx(first.chi2, rel=1e-8)
    assert second.rss is not None
    deviance = result.chi2 + 4 * math.log(second.rss / 4)
    assert result.aic == pytest.approx(deviance + 4, rel=1e-8)


def test_a_result_stored_without_the_fields_still_loads() -> None:
    r"""Its ``chi2`` is the residual sum of squares; the noise model is not known."""
    stored = json.loads(_misra1a(None).model_dump_json())
    del stored["rss"], stored["noise_model"]
    loaded = FitResult.model_validate_json(json.dumps(stored))
    assert loaded.noise_model is None
    assert loaded.rss == loaded.chi2


def test_a_weighted_result_without_rss_does_not_take_chi2_for_it() -> None:
    """With ``noise_model="known_sigma"`` the missing ``rss`` is NaN."""
    stored = json.loads(_misra1a(0.1).model_dump_json())
    del stored["rss"]
    assert math.isnan(FitResult.model_validate_json(json.dumps(stored)).rss)


def test_the_benchmark_compares_fits_without_sigma() -> None:
    """lmfit's AIC with weights keeps ``n ln(chisqr/n)``, so it compares only without them."""
    spec = CaseSpec(
        id="TST-STAT-001",
        name="single gaussian",
        category="easy",
        difficulty=0.1,
        components=[GaussianSpec(amplitude=4.0, center=0.0, sigma=1.0)],
        x_min=-5.0,
        x_max=5.0,
        n_points=60,
        noise=0.05,
        guess_scale=0.05,
    )
    backend = next(b for b in get_backends() if b.name == "spectrafit")
    case = materialize(spec)
    _, data, _ = backend.build(case)
    assert data.sigma is None
    outcome = backend.extract(backend.run(backend.build(case), case), case)
    assert outcome.chi2 == pytest.approx(float(np.sum((case.y - outcome.best_fit) ** 2)), rel=1e-12)
