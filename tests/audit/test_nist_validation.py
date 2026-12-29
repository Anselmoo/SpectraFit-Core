"""A7 — NIST StRD certified-value validation emitter.

``run_nist_validation()`` re-runs 22 of NIST's 27 StRD nonlinear-regression
datasets (Gauss1/2/3 + Lanczos1/2/3 + BoxBOD + Misra1a + Misra1b + MGH17 +
Bennett5 + MGH09 + Eckerle4 + Roszman1 + DanWood + Kirby2 + Hahn1 + Thurber +
Rat42 + Rat43 + Chwirut1 + Chwirut2), and returns a structured
``NistValidation`` whose per-dataset / per-parameter significant-figure
agreement mirrors what the scenario tests assert. This is the data that backs
wire W8 and the honest RUNG_5 unlock.

**Bennett5 note:** Bennett5 is NIST "Higher" difficulty and may not converge to
the certified values from START2.  The ``test_every_dataset_passes_at_threshold``
test excludes Bennett5 from the mandatory pass set; convergence from the LM solver
is exercised separately in ``tests/scenario/nist_strd/test_bennett5.py`` (xfail).

**MGH09 note:** MGH09 is also NIST "Higher" difficulty (Kowalik–Osborne rational
function) and is included in ``_OPTIONAL_DATASETS`` alongside Bennett5.  Kernel
correctness is verified by ``test_mgh09_numpy_oracle_at_certified``; solver
convergence is exercised in ``tests/scenario/nist_strd/test_mgh09.py`` (xfail).
"""

from __future__ import annotations

import json
import math
import platform
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from oracles.audit.nist import (
    _LM_OPTS,
    _RECIPES,
    LANCZOS1_EXCLUSION_REASON,
    NIST_SIGFIG_THRESHOLD,
    _NistRecipe,
    _projected_stderr,
    _sig_figs,
    run_nist_validation,
)
from oracles.trust_ledger import NistDataset, NistParam, NistValidation
from spectrafit_core import FitResult, MeasurementData, fit


def test_run_nist_validation_returns_twenty_two_datasets() -> None:
    v = run_nist_validation()
    assert isinstance(v, NistValidation)
    assert len(v.datasets) == 22
    names = {d.name for d in v.datasets}
    assert names == {
        "Gauss1",
        "Gauss2",
        "Gauss3",
        "Lanczos1",
        "Lanczos2",
        "Lanczos3",
        "BoxBOD",
        "Misra1a",
        "Misra1b",
        "MGH17",
        "Bennett5",
        "MGH09",
        "Eckerle4",
        "Roszman1",
        "DanWood",
        "Kirby2",
        "Hahn1",
        "Thurber",
        "Rat42",
        "Rat43",
        "Chwirut1",
        "Chwirut2",
    }


def test_every_dataset_passes_at_threshold() -> None:
    """All datasets except Bennett5 must pass the certified-value threshold.

    Bennett5 and MGH09 are NIST 'Higher' difficulty and may not converge to the
    certified values from START2 via the LM solver.  They are included in the
    dataset roster for kernel-correctness evidence but excluded from the mandatory
    pass set here (their convergence is exercised separately as xfail in
    tests/scenario/nist_strd/test_bennett5.py and test_mgh09.py).
    """
    v = run_nist_validation()
    # Bennett5 and MGH09 convergence is xfail — exclude from mandatory pass check.
    _OPTIONAL_DATASETS = {"Bennett5", "MGH09"}
    for d in v.datasets:
        assert isinstance(d, NistDataset)
        if d.name in _OPTIONAL_DATASETS:
            continue
        assert d.passed, f"{d.name} failed: min_sig_figs={d.min_sig_figs}"
        assert d.min_sig_figs >= NIST_SIGFIG_THRESHOLD, (
            f"{d.name} only agreed to {d.min_sig_figs} sig figs (threshold {NIST_SIGFIG_THRESHOLD})"
        )
    # Overall v.passed may be False if Bennett5 fails; check only the mandatory set.
    mandatory = [d for d in v.datasets if d.name not in _OPTIONAL_DATASETS]
    assert all(d.passed for d in mandatory), (
        f"Mandatory datasets failed: {[d.name for d in mandatory if not d.passed]}"
    )


def test_per_param_records_certified_and_fitted() -> None:
    v = run_nist_validation()
    g1 = next(d for d in v.datasets if d.name == "Gauss1")
    assert g1.n_params == 8
    assert len(g1.params) == 8
    for p in g1.params:
        assert isinstance(p, NistParam)
        # fitted should be close to certified (these are 10+ sig-fig fits).
        rel = abs(p.fitted - p.certified) / abs(p.certified)
        assert rel < 1e-3
        assert p.sig_figs_agreed >= NIST_SIGFIG_THRESHOLD


def test_dataset_min_sig_figs_is_min_over_params() -> None:
    v = run_nist_validation()
    for d in v.datasets:
        assert d.min_sig_figs == min(p.sig_figs_agreed for p in d.params)


def test_models_named_per_dataset() -> None:
    v = run_nist_validation()
    by_name = {d.name: d for d in v.datasets}
    assert by_name["Lanczos1"].n_params == 6
    assert by_name["Gauss2"].n_params == 8
    # Every dataset declares a human-readable model description.
    for d in v.datasets:
        assert d.model


_PLATFORM = f"{sys.platform}-{platform.machine()}".replace("darwin", "macos")
_SIGFIG_RECORDS: dict[str, dict[str, float]] = json.loads(
    (Path(__file__).parent / "golden" / "nist_sigfigs.json").read_text(encoding="utf-8"),
)["sig_figs"]


def test_stderr_lre_at_least_4(record_property: Callable[[str, object], None]) -> None:
    r"""Every standard error agrees with NIST's certified one to four digits, from START2.

    $\mathrm{LRE} = -\log_{10}(|\hat{s} - s| / s)$. The lowest of the 21 datasets is Thurber with 5.8.
    """
    excluded = {"Lanczos1": LANCZOS1_EXCLUSION_REASON}
    lowest: dict[str, float] = {}
    for dataset in run_nist_validation().datasets:
        counts = [p.stderr_lre for p in dataset.params if p.stderr_lre is not None]
        assert len(counts) == dataset.n_params, dataset.name
        lowest[dataset.name] = min(counts)
    record_property("stderr_lre", lowest)
    checked = {name: lre for name, lre in lowest.items() if name not in excluded}
    assert len(checked) == 21
    assert not {name: lre for name, lre in checked.items() if lre < 4.0}


def test_certified_standard_errors_are_those_of_nist() -> None:
    """The record carries the certified deviation, and a standard error 0.1 % off has no four digits."""
    datasets = {d.name: d for d in run_nist_validation().datasets}
    for recipe in _RECIPES:
        got = {p.name: p.stderr_certified for p in datasets[recipe.name].params}
        assert got == {name: stderr for name, (_, stderr) in recipe.certified.items()}
    assert _sig_figs(1.001, 1.0) < 4.0


def _moved(result: FitResult, key: str, step: float) -> FitResult:
    """``result`` with one fitted value moved by ``step``."""
    parameters = dict(result.parameters)
    old = parameters[key]
    parameters[key] = old.model_copy(update={"value": old.value + step})
    return result.model_copy(update={"parameters": parameters})


@pytest.mark.parametrize("recipe", _RECIPES, ids=lambda recipe: recipe.name)
def test_slopes_are_the_derivatives_of_the_projection(recipe: _NistRecipe) -> None:
    """Central differences of ``project`` over every fitted parameter, those without a slope included."""
    data = MeasurementData(x=recipe.x, y=recipe.y)
    result = fit(recipe.build(recipe.start), data, _LM_OPTS)
    slopes = recipe.slopes(result)
    assert slopes.keys() == recipe.certified.keys()
    for key in result.covariance_param_order or []:
        step = 1e-5 * abs(result.parameters[key].value)
        up = recipe.project(_moved(result, key, step))
        down = recipe.project(_moved(result, key, -step))
        for name, of_name in slopes.items():
            difference = (up[name] - down[name]) / (2 * step)
            assert of_name.get(key, 0.0) == pytest.approx(difference, rel=1e-8, abs=1e-12)


def test_a_product_needs_the_covariance_of_its_factors() -> None:
    """Without the cross term of the covariance the error of Eckerle4 b1 is wrong."""
    recipe = next(r for r in _RECIPES if r.name == "Eckerle4")
    result = fit(recipe.build(recipe.start), MeasurementData(x=recipe.x, y=recipe.y), _LM_OPTS)
    slopes = recipe.slopes(result)["b1"]
    certified = recipe.certified["b1"][1]
    whole = _projected_stderr(result, slopes)
    assert whole is not None
    assert _sig_figs(whole, certified) >= 4.0
    parts = [_projected_stderr(result, {key: slope}) for key, slope in slopes.items()]
    assert all(part is not None for part in parts)
    assert _sig_figs(math.hypot(*(part or 0.0 for part in parts)), certified) < 4.0


def test_a_standard_error_the_covariance_does_not_give_is_none() -> None:
    recipe = next(r for r in _RECIPES if r.name == "DanWood")
    result = fit(recipe.build(recipe.start), MeasurementData(x=recipe.x, y=recipe.y), _LM_OPTS)
    slopes = {"pw.amplitude": 1.0}
    assert _projected_stderr(result, slopes) is not None
    assert _projected_stderr(result, {"pw.offset": 1.0}) is None
    assert _projected_stderr(result.model_copy(update={"covariance": None}), slopes) is None


def test_payloads_without_the_standard_errors_still_parse() -> None:
    old = {"name": "b1", "certified": 1.0, "fitted": 1.0, "sigFigsAgreed": 15.0}
    param = NistParam.model_validate(old)
    assert param.stderr_certified is None
    assert param.stderr_lre is None


@pytest.fixture(scope="module")
def sig_figs() -> dict[str, float]:
    """Significant figures per dataset, as the engine under test reaches them."""
    return {d.name: d.min_sig_figs for d in run_nist_validation().datasets}


def test_sigfig_record_covers_every_dataset(sig_figs: dict[str, float]) -> None:
    for name, record in _SIGFIG_RECORDS.items():
        assert set(record) == set(sig_figs), name


@pytest.mark.parametrize("name", sorted(_SIGFIG_RECORDS["linux-x86_64"]))
def test_sig_figs_do_not_fall_below_the_record(
    name: str,
    sig_figs: dict[str, float],
    record_property: Callable[[str, object], None],
) -> None:
    """Each platform has its own record, because the last digits depend on it.

    Hahn1, for example, reaches 8.5 figures on Linux x86-64 and 7.0 on macOS arm64. The
    records are rounded down to one decimal.
    """
    record_property("sig_figs", sig_figs[name])
    record_property("platform", _PLATFORM)
    if _PLATFORM not in _SIGFIG_RECORDS:
        pytest.skip(f"no record for {_PLATFORM}")
    assert sig_figs[name] >= _SIGFIG_RECORDS[_PLATFORM][name]
