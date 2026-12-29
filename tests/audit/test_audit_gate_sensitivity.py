"""Gate verdict must be robust to ±10% threshold shifts. If a small change in
geomean-speedup or max-Δr² threshold flips the verdict, the threshold IS the
finding and must be reported as fragile."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from oracles import synth
from oracles.bench_contract import GATE_RANK, GATE_STATES, GateState
from oracles.known_failures import KNOWN_FAILURES
from oracles.reports import REPORTS_ROOT, _headline


def evaluate_gate(
    geomean_speedup: float | None,
    max_abs_delta_r2: float | None,
    regression_count: int = 0,
    speed_threshold: float = 1.0,
    r2_threshold: float = 1e-3,
    regression_threshold: int = 0,
) -> GateState:
    """Pure threshold check — no I/O, no manifest access.

    Evaluates the three gate axes (speed, accuracy, regressions) using the
    provided thresholds and returns the worst-of GateState.

    Args:
        geomean_speedup: Geomean speedup value (higher is better).
        max_abs_delta_r2: Maximum absolute delta R² (lower is better).
        regression_count: Number of regressed cases (lower is better).
        speed_threshold: Fail if geomean_speedup < this (default 1.0).
        r2_threshold: Fail if max_abs_delta_r2 > this (default 1e-3).
        regression_threshold: Fail if regression_count > this (default 0).

    Returns:
        GateState: one of "pass", "warn", or "fail".
    """
    if geomean_speedup is None or max_abs_delta_r2 is None:
        return "warn"

    levels: list[GateState] = []

    # Speed axis: higher-is-better → fail if geomean < threshold
    levels.append("fail" if geomean_speedup < speed_threshold else "pass")

    # Accuracy axis: lower-is-better → fail if max_dr2 > threshold
    levels.append("fail" if max_abs_delta_r2 > r2_threshold else "pass")

    # Regressions axis: lower-is-better → fail if count > threshold
    levels.append("fail" if regression_count > regression_threshold else "pass")

    # Aggregate to worst-of via GATE_RANK
    worst_rank = max(GATE_RANK[lvl] for lvl in levels)
    return GATE_STATES[worst_rank]


def _latest_manifest() -> Path | None:
    """Find the most recent manifest.json under .spectrafit_reports/benchmark/."""
    runs = sorted(REPORTS_ROOT.glob("benchmark/*/manifest.json"), reverse=True)
    return runs[0] if runs else None


SHIFTS = (0.9, 1.0, 1.1)
"""Factors on a threshold: 10 % down, unchanged, 10 % up."""


def _assert_verdict_holds(
    manifest: dict[str, Any],
    speed_factors: tuple[float, ...],
    r2_factors: tuple[float, ...],
) -> None:
    """Recompute the verdict of a manifest, then shift the thresholds.

    The regressions are the count in ``regressions``, which the gate uses too.
    ``regression_case_ids`` also names the known failures, which do not count.
    """
    recorded = manifest.get("gate_state")
    geomean = manifest.get("geomean_speedup_vs_baseline") or manifest.get(
        "geomean_speedup_vs_lmfit",
    )
    max_dr2 = manifest.get("max_abs_delta_r2")
    if recorded is None:
        pytest.skip("manifest does not carry gate_state yet")
    if geomean is None or max_dr2 is None:
        pytest.skip("manifest missing geomean / max_dr2")
    regressions = manifest["regressions"]

    baseline = evaluate_gate(geomean, max_dr2, regressions)
    assert baseline == recorded, (
        f"baseline evaluation mismatch: expected {recorded}, got {baseline}"
    )
    for speed_factor in speed_factors:
        for r2_factor in r2_factors:
            verdict = evaluate_gate(
                geomean,
                max_dr2,
                regressions,
                speed_threshold=1.0 * speed_factor,
                r2_threshold=1e-3 * r2_factor,
            )
            assert verdict == recorded, (
                f"gate fragile: speed_factor={speed_factor}, "
                f"r2_factor={r2_factor} flipped {recorded} → {verdict}"
            )


def _manifest_on_disk() -> dict[str, Any]:
    """Read the most recent manifest."""
    path = _latest_manifest()
    assert path is not None
    return json.loads(path.read_text())


@pytest.mark.skipif(_latest_manifest() is None, reason="no run on disk")
def test_gate_robust_to_speed_threshold_perturbation():
    """Gate verdict must not flip when speed threshold moves by ±10%."""
    _assert_verdict_holds(_manifest_on_disk(), SHIFTS, (1.0,))


@pytest.mark.skipif(_latest_manifest() is None, reason="no run on disk")
def test_gate_robust_to_r2_threshold_perturbation():
    """Gate verdict must not flip when R² threshold moves by ±10%."""
    _assert_verdict_holds(_manifest_on_disk(), (1.0,), SHIFTS)


@pytest.mark.skipif(_latest_manifest() is None, reason="no run on disk")
def test_gate_robust_to_both_thresholds():
    """Gate verdict must be robust when both speed and R² thresholds move by ±10%."""
    _assert_verdict_holds(_manifest_on_disk(), SHIFTS, SHIFTS)


@pytest.mark.parametrize(
    ("failed_case", "verdict"),
    [
        pytest.param(KNOWN_FAILURES[0].case_id, "pass", id="known failure"),
        pytest.param("EZ-001", "fail", id="new failure"),
    ],
)
def test_a_known_failure_does_not_change_the_verdict(failed_case: str, verdict: str):
    """The checks above hold for a manifest with one failed case, without a run on disk.

    The manifest is written by the code that writes the one of a real run. Every
    case is fast and exact, so only the failed case can decide the verdict.
    """
    report = synth.build_report()
    suite = []
    for case in report.suite:
        same = case.m[report.baseline_solver_id]
        metrics = case.m | {"spectrafit": same.model_copy(update={"speedup": 5.0})}
        failed = case.id == failed_case
        suite.append(case.model_copy(update={"m": metrics, "regression": failed}))
    manifest = _headline(report.model_copy(update={"suite": suite}))

    assert manifest["regression_case_ids"] == [failed_case]
    assert manifest["gate_state"] == verdict
    _assert_verdict_holds(manifest, SHIFTS, SHIFTS)
