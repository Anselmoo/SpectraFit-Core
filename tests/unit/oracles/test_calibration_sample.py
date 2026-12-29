"""What enters the calibration of the standard errors, and how its interval is formed."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from oracles.backends import get_backends
from oracles.calibration import (
    CalibrationSample,
    collect_calibration_sample,
    noise_generator,
)
from oracles.cases import build_catalog
from oracles.inference import coverage_test
from oracles.inference_report import DEFAULT_CONFIG, _compute_calibration

if TYPE_CHECKING:
    from oracles.backends import Backend
    from oracles.cases import BenchCase


@pytest.fixture(scope="module")
def subject() -> Backend:
    return next(b for b in get_backends() if b.name == "spectrafit")


@pytest.fixture(scope="module")
def catalog() -> dict[str, BenchCase]:
    return {case.id: case for case in build_catalog()}


def test_a_case_without_noise_is_left_out_and_counted(
    subject: Backend,
    catalog: dict[str, BenchCase],
) -> None:
    sample = collect_calibration_sample(
        [catalog["OF-001"], catalog["EZ-001"]],
        subject,
        repeats=2,
    )
    assert (sample.cases, sample.cases_without_noise) == (1, 1)
    # A noiseless case would give pulls of the size of 1e16.
    assert max(abs(p) for p in sample.pulls) < 10


def test_each_fit_has_noise_of_its_own_that_a_new_case_does_not_change(
    subject: Backend,
    catalog: dict[str, BenchCase],
) -> None:
    draws = {
        tuple(noise_generator(1, case, repeat).normal(size=3))
        for case in ("EZ-001", "EZ-002")
        for repeat in (0, 1)
    }
    assert len(draws) == 4
    alone = collect_calibration_sample([catalog["EZ-002"]], subject, repeats=2)
    second = collect_calibration_sample(
        [catalog["EZ-001"], catalog["EZ-002"]],
        subject,
        repeats=2,
    )
    of_second = [p for p, c in zip(second.pulls, second.case_ids, strict=True) if c == 1]
    assert alone.pulls == of_second


def test_a_fixed_or_tied_parameter_is_not_counted_as_missing(
    subject: Backend,
    catalog: dict[str, BenchCase],
) -> None:
    cases = [c for c in catalog.values() if c.spec.fixed_params or c.spec.expr_edges][:4]
    assert cases
    assert collect_calibration_sample(cases, subject, repeats=1).values_without_error == 0


class _Silent:
    """A backend that gives no standard error, for the three ways this can happen."""

    name = "spectrafit"

    def __init__(self, inner: Backend, how: str) -> None:
        self._inner, self._how = inner, how

    def is_supported(self, case: BenchCase) -> bool:
        return self._inner.is_supported(case)

    def fit(self, case: BenchCase, n_reps: int) -> Any:
        if self._how == "fit_raised":
            msg = "no fit"
            raise RuntimeError(msg)
        outcome = self._inner.fit(case, n_reps=n_reps)
        return outcome.model_copy(
            update={
                "success": self._how != "not_successful",
                "param_stderr": dict.fromkeys(outcome.param_stderr),
            },
        )


@pytest.mark.parametrize("how", ["not_successful", "successful_without_errors", "fit_raised"])
def test_a_fit_without_errors_is_counted_with_its_reason_and_adds_no_pull(
    subject: Backend,
    catalog: dict[str, BenchCase],
    how: str,
) -> None:
    silent: Any = _Silent(subject, how)
    sample = collect_calibration_sample([catalog["EZ-001"]], silent, repeats=3)
    assert sample.pulls == []
    assert sample.fits_without_errors == {how: 3}
    record = _compute_calibration(sample, DEFAULT_CONFIG)
    assert not record.skipped, "fits were made, so this is a result and no lack of evidence"
    assert not record.passed
    assert record.fits_without_errors == {how: 3}


def test_only_a_run_without_a_case_to_fit_is_skipped(
    subject: Backend,
    catalog: dict[str, BenchCase],
) -> None:
    sample = collect_calibration_sample([catalog["OF-001"]], subject, repeats=2)
    for nothing in (None, sample):
        assert _compute_calibration(nothing, DEFAULT_CONFIG).skipped


@pytest.mark.parametrize("value", [float("nan"), float("inf")], ids=["nan", "inf"])
@pytest.mark.parametrize("field", ["param_stderr", "params"])
def test_a_number_that_is_not_finite_counts_as_missing(
    subject: Backend,
    catalog: dict[str, BenchCase],
    field: str,
    value: float,
) -> None:
    class _Broken(_Silent):
        def fit(self, case: BenchCase, n_reps: int) -> Any:
            outcome = self._inner.fit(case, n_reps=n_reps)
            values = dict(getattr(outcome, field))
            return outcome.model_copy(update={field: values | {next(iter(values)): value}})

    broken: Any = _Broken(subject, "")
    whole = collect_calibration_sample([catalog["EZ-001"]], subject, repeats=2)
    sample = collect_calibration_sample([catalog["EZ-001"]], broken, repeats=2)
    assert sample.values_without_error == 2
    assert len(sample.pulls) == len(whole.pulls) - 2


def test_a_standard_error_so_small_that_the_quotient_overflows_is_a_miss(
    subject: Backend,
    catalog: dict[str, BenchCase],
) -> None:
    class _Tiny(_Silent):
        def fit(self, case: BenchCase, n_reps: int) -> Any:
            outcome = self._inner.fit(case, n_reps=n_reps)
            return outcome.model_copy(
                update={"param_stderr": dict.fromkeys(outcome.param_stderr, 1e-320)},
            )

    tiny: Any = _Tiny(subject, "")
    sample = collect_calibration_sample([catalog["EZ-001"]], tiny, repeats=8)
    record = _compute_calibration(sample, DEFAULT_CONFIG)
    assert (record.n, record.coverage, record.passed) == (len(sample.pulls), 0.0, False)
    assert record.n >= 20


@pytest.mark.parametrize("n_cases", [1, 30])
def test_one_fit_per_case_does_not_give_an_interval_without_width(n_cases: int) -> None:
    pulls = ([0.0] * 17 + [2.0] * 8) * n_cases
    ids = [case for case in range(n_cases) for _ in range(25)]
    stat = coverage_test(pulls, fit_ids=ids, case_ids=ids)
    alone = coverage_test(pulls)
    assert stat.coverage_ci_lo <= alone.coverage_ci_lo < alone.coverage_ci_hi <= stat.coverage_ci_hi
    assert not stat.passed


def _sample(width: float, *, per_fit: int, shared: float) -> CalibrationSample:
    """40 cases with 16 fits; ``shared`` is the part of a pull common to its fit."""
    rng = np.random.default_rng(3)
    common = rng.standard_normal((40, 16, 1))
    own = rng.standard_normal((40, 16, per_fit))
    pulls = width * (np.sqrt(shared) * common + np.sqrt(1 - shared) * own)
    case, fit, _ = np.indices(pulls.shape)
    return CalibrationSample(
        pulls=pulls.ravel().tolist(),
        fit_ids=(case * 16 + fit).ravel().tolist(),
        case_ids=case.ravel().tolist(),
        repeats=16,
        seed=0,
        cases=40,
        cases_without_noise=0,
        fits_without_errors={},
        values_without_error=0,
    )


@pytest.mark.parametrize(("width", "passed"), [(1.0, True), (1.6, False), (1 / 1.6, False)])
def test_the_verdict_finds_errors_that_are_too_small_or_too_large(
    width: float,
    passed: bool,
) -> None:
    record = _compute_calibration(_sample(width, per_fit=20, shared=0.0), DEFAULT_CONFIG)
    assert record.passed is passed
    assert record.n_fits == 640


def test_the_interval_grows_when_the_values_of_a_fit_hang_together() -> None:
    def width_of(shared: float, *, over_fits: bool) -> float:
        s = _sample(1.0, per_fit=20, shared=shared)
        labels = {"fit_ids": s.fit_ids, "case_ids": s.case_ids} if over_fits else {}
        stat = coverage_test(s.pulls, **labels)
        return stat.coverage_ci_hi - stat.coverage_ci_lo

    assert width_of(0.0, over_fits=True) == pytest.approx(width_of(0.0, over_fits=False), rel=0.15)
    assert width_of(0.8, over_fits=True) > 2 * width_of(0.8, over_fits=False)


def test_labels_are_needed_together() -> None:
    with pytest.raises(ValueError, match="together"):
        coverage_test([0.1] * 30, fit_ids=[0] * 30)
