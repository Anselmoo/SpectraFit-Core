"""Say when a statistical record of a run contradicts itself.

The gate and the audit read these records from a file. A record that says "passed" while its
own numbers say otherwise, or that has no numbers, is broken evidence: it must neither
pass nor look like a check that was not made.
"""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, Any

from oracles.bench_contract import CalibrationResult, SpeedInferenceResult
from oracles.inference_report import DEFAULT_CONFIG

if TYPE_CHECKING:
    from pathlib import Path


def read_records(
    results_path: Path,
) -> tuple[CalibrationResult | None, SpeedInferenceResult | None]:
    """Read the calibration and the speed record of a run; None for each that is absent.

    Raises:
        OSError: When the results cannot be read.
        ValueError: When they are no JSON, or a record that is there is no valid record.
    """
    results = json.loads(results_path.read_text(encoding="utf-8"))
    inference: Any = results.get("inference") if isinstance(results, dict) else results
    if inference is None:
        return None, None
    if not isinstance(inference, dict) or not inference:
        msg = "the statistics of the run are empty or of the wrong form"
        raise ValueError(msg)
    calibration = inference.get("calibration")
    speed = inference.get("speedInference")
    return (
        None if calibration is None else CalibrationResult.model_validate(calibration),
        None if speed is None else SpeedInferenceResult.model_validate(speed),
    )


def too_few_values(calibration: CalibrationResult) -> bool:
    """Whether fits were made but too few standard errors came back to form a share."""
    return not calibration.skipped and calibration.n < DEFAULT_CONFIG.min_pulls


def calibration_contradiction(c: CalibrationResult) -> str | None:
    """Return what is wrong with a calibration record, or None."""
    if c.skipped:
        if c.passed:
            return "skipped and passed at once"
        return "skipped although cases were fitted" if c.cases else None
    numbers = (c.coverage, c.coverage_ci_lo, c.coverage_ci_hi, c.nominal, c.equivalence_margin)
    if not all(math.isfinite(x) for x in numbers):
        return "a number is not finite"
    if c.n > 0 and c.n_fits == 0:
        return "values without a fit"
    if too_few_values(c):
        return "passed with too few values" if c.passed else None
    if not c.coverage_ci_lo <= c.coverage <= c.coverage_ci_hi:
        return "the share lies outside its own interval"
    if not c.passed:
        return None
    if (c.nominal, c.equivalence_margin) != (
        DEFAULT_CONFIG.coverage_nominal,
        DEFAULT_CONFIG.calibration_margin,
    ):
        return "passed with other limits than the ones in force"
    inside = (
        c.coverage_ci_lo >= c.nominal - c.equivalence_margin
        and c.coverage_ci_hi <= c.nominal + c.equivalence_margin
    )
    return None if inside else "passed outside its own limits"


def speed_contradiction(s: SpeedInferenceResult) -> str | None:
    """Return what is wrong with a speed record, or None."""
    if s.skipped:
        return "skipped and passed at once" if s.passed else None
    if not all(math.isfinite(x) for x in (s.geomean_speedup, s.ci_lo, s.ci_hi)):
        return "a number is not finite"
    if not s.ci_lo <= s.geomean_speedup <= s.ci_hi:
        return "the speed-up lies outside its own interval"
    if s.passed and not (s.ci_lo > 1.0 and s.excludes_one):
        return "passed although the interval reaches 1"
    return None
