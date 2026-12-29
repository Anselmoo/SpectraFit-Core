"""The gate command stops on the two statistical verdicts of its run.

The evaluation behind the command already formed these verdicts, but the command dropped
them: a run whose standard errors were not calibrated printed "passed" and exited with 0.
These tests therefore go through the command itself, exit code and ``--json`` included.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest
from oracles import cli, reports, synth
from oracles.known_failures import KNOWN_FAILURES
from typer.testing import CliRunner

if TYPE_CHECKING:
    from pathlib import Path

    from typer.testing import Result

CALIBRATED: dict[str, Any] = {
    "n": 20000,
    "coverage": 0.684,
    "coverageCiLo": 0.673,
    "coverageCiHi": 0.695,
    "nominal": 0.6827,
    "binomialP": 0.7,
    "ksStat": 0.01,
    "ksP": 0.5,
    "alpha": 0.025,
    "equivalenceMargin": 0.03,
    "passed": True,
    "skipped": False,
    "nFits": 2300,
    "cases": 147,
    "casesWithoutNoise": 20,
    "fitsWithoutErrors": {"not_successful": 52},
    "valuesWithoutError": 100,
}
FASTER: dict[str, Any] = {
    "geomeanSpeedup": 9.7,
    "ciLo": 8.1,
    "ciHi": 11.5,
    "excludesOne": True,
    "signP": 1e-9,
    "wilcoxonP": 1e-9,
    "alpha": 0.025,
    "passed": True,
    "skipped": False,
}


def _gate(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    *args: str,
    calibration: object = CALIBRATED,
    speed: object = FASTER,
) -> Result:
    """Write one run with the given records and call the command on it."""
    monkeypatch.setattr(cli, "REPORTS_ROOT", root)
    for name in ("latest_results", "latest_run_dir"):
        original = getattr(reports, name)
        monkeypatch.setattr(cli, name, lambda category, f=original: f(category, root=root))
    monkeypatch.setattr(cli, "read_perf_baseline", lambda: None)
    report = synth.build_report()
    # The listed known failures still fail, so nothing but the records decides.
    listed = {entry.case_id for entry in KNOWN_FAILURES}
    suite = [case.model_copy(update={"regression": case.id in listed}) for case in report.suite]
    run_dir = reports.write_run(report.model_copy(update={"suite": suite}), root=root)
    path = run_dir / "results.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["inference"] = {"calibration": calibration, "speedInference": speed}
    path.write_text(json.dumps(payload), encoding="utf-8")
    # The synthetic report has no accuracy parity; that axis is not what is tested here.
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_path.write_text(json.dumps({**manifest, "max_abs_delta_r2": 0.0}), encoding="utf-8")
    return CliRunner().invoke(cli.app, ["gate", *args])


@pytest.fixture
def run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Return a function that writes a run and calls the gate on it."""
    return lambda *args, **records: _gate(tmp_path, monkeypatch, *args, **records)


def test_a_run_with_good_records_passes_and_names_both_checks(run: Any) -> None:
    result = run("--json")
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["status"] == "pass"
    assert payload["axes"]["sigma_calibration"]["pass"] is True
    assert payload["axes"]["speed_inference"]["pass"] is True
    assert payload["not_checked"] == []


@pytest.mark.parametrize(
    ("records", "axis", "words"),
    [
        (
            {
                "calibration": {
                    **CALIBRATED,
                    "coverage": 0.636,
                    "coverageCiLo": 0.62,
                    "coverageCiHi": 0.65,
                    "passed": False,
                },
            },
            "sigma_calibration",
            "standard errors are not calibrated: 63.6%",
        ),
        (
            {"speed": {**FASTER, "ciLo": 0.9, "excludesOne": False, "passed": False}},
            "speed_inference",
            "the speed-up is not established",
        ),
    ],
)
def test_a_failed_verdict_stops_the_command(
    run: Any,
    records: dict[str, Any],
    axis: str,
    words: str,
) -> None:
    text = run(**records)
    assert text.exit_code == 1, text.output
    assert words in text.output
    assert "passed" not in text.stdout
    as_json = run("--json", **records)
    assert as_json.exit_code == 1
    payload = json.loads(as_json.stdout)
    assert payload["status"] == "fail"
    assert payload["axes"][axis]["pass"] is False
    assert any(words in failure for failure in payload["failures"])


@pytest.mark.parametrize(
    "records",
    [
        pytest.param({"calibration": {"n": 3}}, id="fields-missing"),
        pytest.param({"speed": "broken"}, id="text"),
        pytest.param({"calibration": {}}, id="empty"),
        pytest.param({"speed": []}, id="empty-list"),
        pytest.param({"calibration": False}, id="false"),
        pytest.param({"calibration": {**CALIBRATED, "coverageCiLo": 0.4}}, id="passed-outside"),
        pytest.param({"calibration": {**CALIBRATED, "coverageCiLo": float("nan")}}, id="nan"),
        pytest.param({"calibration": {**CALIBRATED, "n": 0}}, id="passed-without-values"),
        pytest.param({"calibration": {**CALIBRATED, "coverage": 0.1}}, id="share-outside"),
        pytest.param({"calibration": {**CALIBRATED, "coverage": float("nan")}}, id="share-nan"),
        pytest.param({"calibration": {**CALIBRATED, "coverageCiLo": 0.70}}, id="interval-turned"),
        pytest.param({"calibration": {**CALIBRATED, "equivalenceMargin": 0.5}}, id="own-margin"),
        pytest.param({"calibration": {**CALIBRATED, "skipped": True}}, id="skipped-and-passed"),
        pytest.param(
            {"calibration": {**CALIBRATED, "skipped": True, "passed": False}},
            id="skipped-with-cases",
        ),
        pytest.param({"speed": {**FASTER, "ciLo": 0.9}}, id="passed-although-not-faster"),
        pytest.param({"speed": {**FASTER, "geomeanSpeedup": float("nan")}}, id="speed-nan"),
        pytest.param({"speed": {**FASTER, "geomeanSpeedup": 0.5}}, id="speed-outside"),
        pytest.param({"speed": {**FASTER, "excludesOne": False}}, id="speed-and-its-flag"),
        pytest.param({"speed": {**FASTER, "skipped": True}}, id="speed-skipped-and-passed"),
    ],
)
def test_records_that_cannot_be_read_are_an_error_and_not_absence(
    run: Any,
    records: dict[str, Any],
) -> None:
    text = run(**records)
    assert text.exit_code == 2, text.output
    assert "cannot be read" in text.output
    as_json = run("--json", **records)
    assert as_json.exit_code == 2
    assert json.loads(as_json.stdout)["status"] == "error"


@pytest.mark.parametrize(
    "missing",
    [None, {**CALIBRATED, "passed": False, "skipped": True, "cases": 0}],
    ids=["absent", "skipped"],
)
def test_a_check_without_evidence_is_named_and_does_not_stop(run: Any, missing: object) -> None:
    result = run("--json", calibration=missing)
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["not_checked"] == ["sigma_calibration"]
    assert "sigma_calibration" not in payload["axes"]
    assert "sigma_calibration: not checked" in run(calibration=missing).output


def test_the_text_says_what_the_coverage_leaves_out(run: Any) -> None:
    out = run().output
    assert "left out: 20 cases without noise" in out
    assert "not part of this share: 52 of 2352 fits without any error (not_successful 52)" in out
    assert "not part of this share: 100 single values without one" in out
    axis = json.loads(run("--json").stdout)["axes"]["sigma_calibration"]
    assert (axis["fits"], axis["fits_without_errors"], axis["values_without_error"]) == (
        2300,
        52,
        100,
    )


def test_a_solver_that_gives_no_standard_errors_stops_the_command(run: Any) -> None:
    nothing = {
        **CALIBRATED,
        "n": 0,
        "coverage": 0.0,
        "coverageCiLo": 0.0,
        "coverageCiHi": 0.0,
        "passed": False,
        "nFits": 0,
        "fitsWithoutErrors": {"successful_without_errors": 2352},
    }
    result = run(calibration=nothing)
    assert result.exit_code == 1, result.output
    assert "only 0 values came with a standard error, too few to judge" in result.output


def test_a_list_of_cases_that_cannot_be_read_is_named(
    run: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli, "_gate_load_suite_ids", lambda _path: None)
    assert "known_failures" in json.loads(run("--json").stdout)["not_checked"]
    assert "known_failures: not checked" in run().output
