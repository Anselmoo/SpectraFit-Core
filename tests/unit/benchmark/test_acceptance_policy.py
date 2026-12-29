r"""The acceptance policy ``r2_floor`` beside the solver's own verdict.

A fit that its solver reports as failed is accepted by the policy when it explains the data to
$r^2 \ge 0.9$. The benchmark records both verdicts, the gate names the cases whose status the
policy changes, and only ``gate --acceptance r2_floor`` judges by it.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from oracles import cli
from oracles.backends._base import Backend, BackendOutcome
from oracles.cli import app
from oracles.engine import ACCEPTANCE_R2_FLOOR, _accepted_by_policy, run_suite
from typer.testing import CliRunner


def _outcome(*, success: bool, r2: float, reduced_chi2: float = 1.0) -> BackendOutcome:
    return BackendOutcome(
        backend="spectrafit",
        success=success,
        r2=r2,
        chi2=1.0,
        reduced_chi2=reduced_chi2,
        aic=0.0,
        bic=0.0,
        n_iter=1,
        params={"p0.amplitude": 1.0},
        param_stderr={"p0.amplitude": None},
        best_fit=np.zeros(4),
        cost_history=[],
        gradient_norm_history=[],
        history_source="reconstructed",
        timing_ms=[1.0],
    )


@pytest.mark.parametrize(
    ("success", "r2", "accepted"),
    [
        (True, 0.99, True),
        (True, 0.2, True),
        (False, 0.99, True),
        (False, ACCEPTANCE_R2_FLOOR, True),
        (False, math.nextafter(ACCEPTANCE_R2_FLOOR, 0.0), False),
        (False, -3.0, False),
        (True, math.nan, False),
        (False, math.inf, False),
    ],
)
def test_the_policy(*, success: bool, r2: float, accepted: bool) -> None:
    assert _accepted_by_policy(_outcome(success=success, r2=r2)) is accepted


def test_the_policy_refuses_a_fit_without_a_finite_chi2() -> None:
    assert not _accepted_by_policy(_outcome(success=True, r2=0.99, reduced_chi2=math.nan))


class _Fixed(Backend):
    """A backend that returns the outcome it was given, or ``None`` for a crash."""

    def __init__(self, name: str, outcome: BackendOutcome | None) -> None:
        self.name = name
        self._outcome = outcome

    def is_supported(self, case: Any) -> bool:
        return True

    def build(self, case: Any) -> Any:
        raise NotImplementedError

    def run(self, model: Any, case: Any) -> Any:
        raise NotImplementedError

    def extract(self, raw: Any, case: Any) -> BackendOutcome:
        raise NotImplementedError

    def fit(self, case: Any, n_reps: int = 1) -> BackendOutcome:
        if self._outcome is None:
            msg = "no fit"
            raise RuntimeError(msg)
        return self._outcome


def _case() -> Any:
    return SimpleNamespace(
        id="CX-000",
        name="a case",
        category="complex",
        difficulty=0.5,
        y=np.zeros(4),
        spec=SimpleNamespace(noise=0.0),
        recover=False,
    )


@pytest.mark.parametrize(
    ("subject", "oracle", "regression", "accepted"),
    [
        (_outcome(success=True, r2=0.99), _outcome(success=True, r2=0.99), False, True),
        (_outcome(success=False, r2=0.99), _outcome(success=True, r2=0.99), True, True),
        (_outcome(success=False, r2=0.5), _outcome(success=True, r2=0.99), True, False),
        (_outcome(success=False, r2=0.99), _outcome(success=False, r2=0.5), True, False),
        (_outcome(success=False, r2=0.99), None, True, False),
    ],
)
def test_a_suite_row_carries_both_verdicts(
    *,
    subject: BackendOutcome,
    oracle: BackendOutcome | None,
    regression: bool,
    accepted: bool,
) -> None:
    (row,) = run_suite([_case()], [_Fixed("spectrafit", subject), _Fixed("lmfit", oracle)], 1)
    assert row.regression is regression
    assert row.accepted_by_policy is accepted
    metric = json.loads(row.model_dump_json(by_alias=True))["m"]["spectrafit"]
    assert metric["success"] is subject.success
    assert metric["acceptedByPolicy"] is _accepted_by_policy(subject)


SUITE = [
    {"id": "CX-001", "regression": True, "acceptedByPolicy": True},
    {"id": "CX-002", "regression": False, "acceptedByPolicy": True},
    {"id": "OF-003", "regression": True, "acceptedByPolicy": False},
]


def _gate(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    suite: list[dict[str, Any]],
    *args: str,
) -> Any:
    run_dir = tmp_path / "benchmark" / "run_001"
    run_dir.mkdir(parents=True)
    manifest = {
        "geomean_speedup_vs_baseline": 12.0,
        "max_abs_delta_r2": 1.0e-4,
        "regression_case_ids": [c["id"] for c in suite if c["regression"]],
        "nonfinite_dr2_case_ids": [],
        "baseline_solver_id": "lmfit",
    }
    (run_dir / "results.json").write_text(json.dumps({"suite": suite}))
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(cli, "latest_run_dir", lambda _category: run_dir)
    monkeypatch.setattr(cli, "latest_results", lambda _category: run_dir / "results.json")
    monkeypatch.setattr(cli, "read_perf_baseline", lambda: None)
    return CliRunner().invoke(app, ["gate", *args])


def test_the_gate_names_the_changed_cases_and_judges_as_before(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    result = _gate(monkeypatch, tmp_path, SUITE)
    assert "status changed by the acceptance policy r2_floor (1): CX-001\n" in result.output
    assert " - 2 case(s) regressed (max allowed 0): CX-001, OF-003" in result.output
    assert result.exit_code == 1


def test_the_option_judges_by_the_policy(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    result = _gate(monkeypatch, tmp_path, SUITE, "--acceptance", "r2_floor", "--json")
    payload = json.loads(result.output)
    assert payload["regression_case_ids"] == ["OF-003"]
    assert payload["accepted_by_policy_case_ids"] == ["CX-001"]
    assert payload["known_failures"] == []
    assert result.exit_code == 1


def test_the_option_passes_when_every_failure_is_accepted(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    result = _gate(monkeypatch, tmp_path, SUITE[:2], "--acceptance", "r2_floor")
    assert result.exit_code == 0, result.output
    assert "regression gate passed" in result.output


def test_a_run_without_the_verdict_cannot_be_judged_by_it(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    old = [{"id": "CX-001", "regression": True}]
    result = _gate(monkeypatch, tmp_path, old, "--acceptance", "r2_floor")
    assert result.exit_code == 2
    assert "has no verdict of the acceptance policy" in result.output


def test_an_unknown_policy_is_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert _gate(monkeypatch, tmp_path, SUITE, "--acceptance", "always").exit_code == 2
