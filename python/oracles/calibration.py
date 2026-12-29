r"""Collect the sample behind the $\sigma$-calibration check.

The check asks one question of the solver under test: do its standard errors describe the
scatter of its results? A pull is (fitted value - true value) / standard error, and about
68 % of the pulls should lie within $\pm 1$.

What may be pooled follows from that question:

- A case without noise has no scatter. Its standard errors are rounding, so it is left out
  and counted in ``cases_without_noise``.
- Every fit gets noise of its own, seeded by the case id and the repeat. With one noise
  series for all cases their pulls would rise and fall together.
- The pulls of one fit belong together (they come from the same noise), so each carries the
  number of its fit and of its case; the interval is formed over fits.
- A fit without any standard error says nothing about calibration. It is counted with its
  reason, because the coverage speaks only about the fits that gave some. If hardly any fit
  gave some, the check fails.
- A value or standard error that is no finite number counts as missing.
- The noise is Gaussian in every case. Outliers that a case plants in its own data are not
  part of these fits.
- Where two equal peaks change places, the names are not swapped back. That counts against
  the solver.
"""

from __future__ import annotations

import hashlib
import math
import sys
from collections import Counter
from typing import TYPE_CHECKING, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

from oracles import metrics
from oracles._engine_base import _safe_fit
from oracles._engine_profile import independent_true_params
from oracles.cases import curve

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from oracles.backends import Backend
    from oracles.cases import BenchCase

CALIBRATION_SEED = 20260603
"""Base of the noise of the calibration fits, fixed so that a run can be repeated."""

CALIBRATION_REPEATS = 16
"""Fits per case, each with noise of its own."""

SUBJECT_BACKEND = "spectrafit"
"""The solver whose standard errors are checked."""

NoErrorReason = Literal["not_successful", "successful_without_errors", "fit_raised"]
"""Why a whole fit contributes no pull."""


class CalibrationSample(BaseModel):
    """Pulls of the calibration fits, with the fit and the case each one comes from.

    Attributes:
        pulls: One value per free parameter with a standard error.
        fit_ids: Number of the fit each pull comes from.
        case_ids: Number of the case each pull comes from.
        repeats: Fits per case.
        seed: Base of the noise.
        cases: Cases with noise, the ones that were fitted.
        cases_without_noise: Cases left out because they have no noise.
        fits_without_errors: Fits that gave no standard error at all, by reason.
        values_without_error: Free parameters without a standard error in the other fits.
    """

    model_config = ConfigDict(extra="forbid")

    pulls: list[float]
    fit_ids: list[int]
    case_ids: list[int]
    repeats: int
    seed: int
    cases: int
    cases_without_noise: int
    fits_without_errors: dict[NoErrorReason, int]
    values_without_error: int


def noise_generator(seed: int, case_id: str, repeat: int) -> np.random.Generator:
    """Return the noise generator of one fit.

    It depends on the case id and not on the position in the catalog, so a new case does
    not change the noise of the others.
    """
    number = int.from_bytes(hashlib.sha256(case_id.encode()).digest()[:8], "big")
    return np.random.default_rng(np.random.SeedSequence([seed, number, repeat]))


def _finite(values: Mapping[str, float | None]) -> dict[str, float]:
    """Drop what is no number: such a value or standard error counts as missing."""
    return {k: v for k, v in values.items() if v is not None and math.isfinite(v)}


def _in_range(pull: float) -> float:
    """Keep a quotient too large for a float: its standard error is far too small, a miss."""
    return max(-sys.float_info.max, min(sys.float_info.max, pull))


def _free_true_params(case: BenchCase) -> dict[str, float]:
    """Truth of the parameters the fit estimates: neither tied nor held fixed."""
    fixed = {f"{node}.{name}" for node, names in case.spec.fixed_params.items() for name in names}
    return {k: v for k, v in independent_true_params(case).items() if k not in fixed}


def collect_calibration_sample(
    catalog: Sequence[BenchCase],
    backend: Backend,
    *,
    repeats: int = CALIBRATION_REPEATS,
    seed: int = CALIBRATION_SEED,
) -> CalibrationSample:
    """Fit every case with noise ``repeats`` times and pool the pulls of ``backend``."""
    noisy = [case for case in catalog if case.spec.noise > 0.0]
    pulls: list[float] = []
    fit_ids: list[int] = []
    case_ids: list[int] = []
    without: Counter[NoErrorReason] = Counter()
    values_without = 0
    for case_number, case in enumerate(noisy):
        truth = _free_true_params(case)
        clean = curve(case.x, case.comp_true)
        for repeat in range(repeats):
            rng = noise_generator(seed, case.id, repeat)
            y = clean + rng.normal(0.0, case.spec.noise, case.x.size)
            outcome = _safe_fit(backend, case.model_copy(update={"y": y}), n_reps=1)
            if outcome is None:
                without["fit_raised"] += 1
                continue
            errors: dict[str, float | None] = {**_finite(outcome.param_stderr)}
            found = [
                _in_range(sample.pull)
                for sample in metrics.iter_valid_pulls(
                    [_finite(outcome.params)],
                    [errors],
                    truth,
                )
            ]
            if not found:
                without[
                    "not_successful" if not outcome.success else "successful_without_errors"
                ] += 1
                continue
            values_without += len(truth) - len(found)
            pulls += found
            fit_ids += [case_number * repeats + repeat] * len(found)
            case_ids += [case_number] * len(found)
    return CalibrationSample(
        pulls=pulls,
        fit_ids=fit_ids,
        case_ids=case_ids,
        repeats=repeats,
        seed=seed,
        cases=len(noisy),
        cases_without_noise=len(catalog) - len(noisy),
        fits_without_errors=dict(without),
        values_without_error=values_without,
    )
