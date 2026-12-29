"""A check that rests on tests passes only if they ran on this commit and after this run."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from oracles import cli, reports
from oracles.audit import outcomes, runner, wires
from oracles.audit.outcomes import AuditTestRecord, BenchmarkRun
from oracles.synth import build_report
from typer.testing import CliRunner

COMMIT = "a" * 40
RUN = BenchmarkRun(commit=COMMIT[:9], changed_files=False, finished_unix=1000.0)
REPO = Path(__file__).resolve().parents[2]
TESTS = {
    "W1": "tests/audit/test_audit_synth_invariants.py::test_one",
    "W2d": "tests/audit/test_audit_solver_output_oracle.py::test_one",
    "W3": "tests/audit/test_audit_results_roundtrip.py::"
    "test_results_json_canonical_roundtrip[benchmark/run_2]",
    "W4": "tests/audit/test_audit_api_schema.py::test_one",
    "W6": "tests/audit/test_audit_gate_state_parity.py::test_one",
}


def _record(**changes: Any) -> AuditTestRecord:
    fields: dict[str, Any] = {
        "commit": COMMIT,
        "changed_files": False,
        "started_unix": 2000.0,
        "complete": True,
        "outcomes": dict.fromkeys(TESTS.values(), "passed"),
    }
    return AuditTestRecord.model_validate(fields | changes)


def _statuses(
    record: AuditTestRecord | None,
    run: BenchmarkRun | None = RUN,
    category: str = "benchmark/run_2",
) -> dict[str, str]:
    found = [
        *wires.wire_w1_synth_invariants(record, run),
        *wires.wire_w2d_solver_output_oracle(record, run),
        *wires.wire_w3_results_roundtrip("benchmark/run_2", record, run),
        *wires.wire_w4_api_schema(category, record, run),
        *wires.wire_w6_gate_state_parity(category, record, run),
    ]
    return {wire.wire_id: wire.status for wire in found}


def test_a_clean_session_on_this_commit_after_the_run_counts() -> None:
    assert _statuses(_record()) == dict.fromkeys(TESTS, "pass")


@pytest.mark.parametrize(
    ("record", "run"),
    [
        pytest.param(None, RUN, id="no-record"),
        pytest.param(_record(started_unix=999.0), RUN, id="tests-began-before-the-end-of-the-run"),
        pytest.param(_record(commit="b" * 40), RUN, id="other-commit"),
        pytest.param(_record(commit=None), RUN, id="tests-without-commit"),
        pytest.param(_record(changed_files=True), RUN, id="changed-files"),
        pytest.param(_record(complete=False), RUN, id="tests-picked-by-name"),
        pytest.param(_record(outcomes={}), RUN, id="tests-did-not-run"),
        pytest.param(
            _record(outcomes=dict.fromkeys(TESTS.values(), "skipped")),
            RUN,
            id="tests-skipped",
        ),
        pytest.param(_record(), None, id="no-results"),
        pytest.param(
            _record(),
            RUN.model_copy(update={"changed_files": True}),
            id="run-on-changed-files",
        ),
        pytest.param(
            _record(),
            RUN.model_copy(update={"changed_files": None}),
            id="run-says-nothing-about-its-files",
        ),
        pytest.param(
            _record(),
            RUN.model_copy(update={"commit": None, "finished_unix": 1000.0}),
            id="run-without-commit",
        ),
        pytest.param(
            _record(),
            RUN.model_copy(update={"commit": "", "finished_unix": 1000.0}),
            id="run-with-empty-commit",
        ),
        pytest.param(
            _record(),
            RUN.model_copy(update={"commit": COMMIT, "finished_unix": None}),
            id="run-without-end",
        ),
    ],
)
def test_anything_unproven_is_not_asserted(
    record: AuditTestRecord | None,
    run: BenchmarkRun | None,
) -> None:
    assert _statuses(record, run) == dict.fromkeys(TESTS, "skipped")


@pytest.mark.parametrize("wire", [pytest.param(name, id=name) for name in TESTS])
def test_a_failed_test_fails_its_own_check_only(wire: str) -> None:
    tests = dict.fromkeys(TESTS.values(), "passed") | {TESTS[wire]: "failed"}
    assert _statuses(_record(outcomes=tests)) == dict.fromkeys(TESTS, "pass") | {wire: "fail"}


def test_one_skipped_test_of_a_file_is_enough_to_withhold_pass() -> None:
    tests = dict.fromkeys(TESTS.values(), "passed") | {
        "tests/audit/test_audit_api_schema.py::test_two": "skipped",
    }
    assert _statuses(_record(outcomes=tests))["W4"] == "skipped"


def test_the_failure_of_an_older_run_does_not_mark_this_one() -> None:
    older = TESTS["W3"].replace("run_2", "run_1")
    tests = dict.fromkeys(TESTS.values(), "passed") | {older: "failed"}
    assert _statuses(_record(outcomes=tests))["W3"] == "pass"


@pytest.mark.usefixtures("no_runtime_l3")
@pytest.mark.parametrize(
    ("started", "expected"),
    [pytest.param(999.0, "skipped", id="old-file"), pytest.param(2000.0, "pass", id="new-file")],
)
def test_the_audit_of_a_run_does_not_believe_an_old_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    started: float,
    expected: str,
) -> None:
    run_dir = tmp_path / "benchmark" / "run_2"
    run_dir.mkdir(parents=True)
    report = build_report().model_copy(
        update={"git_commit": COMMIT[:9], "run_finished_unix": 1000.0, "git_changed_files": False},
    )
    (run_dir / "results.json").write_text(report.model_dump_json(by_alias=True), encoding="utf-8")
    planted = tmp_path / "audit-tests.json"
    planted.write_text(_record(started_unix=started).model_dump_json(), encoding="utf-8")
    monkeypatch.setattr(outcomes, "OUTCOMES_PATH", planted)

    block = runner.run_audit(run_dir).block

    assert {w.wire_id: w.status for w in block.wires if w.wire_id in TESTS} == dict.fromkeys(
        TESTS,
        expected,
    )


@pytest.mark.parametrize(
    "text",
    [pytest.param("{", id="broken"), pytest.param('{"commit": 1}', id="wrong-fields")],
)
def test_a_record_that_cannot_be_read_counts_as_none(tmp_path: Path, text: str) -> None:
    path = tmp_path / "audit-tests.json"
    path.write_text(text, encoding="utf-8")
    assert outcomes.read_record(path) is None


def _session(
    tmp_path: Path,
    *arguments: str,
    sources: str = str(REPO / "python"),
) -> subprocess.CompletedProcess[str]:
    """Run pytest on one planted audit test, with the hooks of this repository.

    ``sources`` is absolute: a relative PYTHONPATH leads nowhere from ``tmp_path``.
    """
    audit = tmp_path / "tests" / "audit"
    audit.mkdir(parents=True, exist_ok=True)
    source = (REPO / "tests" / "conftest.py").read_text(encoding="utf-8")
    (tmp_path / "tests" / "conftest.py").write_text(source, encoding="utf-8")
    (audit / "test_planted.py").write_text("def test_good():\n    pass\n", encoding="utf-8")
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")

    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests/audit", *arguments],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": sources},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


@pytest.mark.parametrize(
    ("arguments", "complete", "outcome"),
    [
        pytest.param([], True, "passed", id="whole-file"),
        pytest.param(["-k", "good"], False, "passed", id="picked-by-name"),
        pytest.param(["-m", "not other"], False, "passed", id="picked-by-mark"),
        pytest.param(["--stepwise"], False, "passed", id="stepwise"),
        pytest.param(["--ignore", "tests/other"], False, "passed", id="part-left-out"),
        pytest.param(["-n", "2"], True, "passed", id="with-workers"),
    ],
)
def test_a_session_leaves_its_record_when_every_test_passed(
    tmp_path: Path,
    arguments: list[str],
    complete: bool,
    outcome: str,
) -> None:
    done = _session(tmp_path, *arguments)

    assert done.returncode == 0, done.stdout + done.stderr
    record = json.loads((tmp_path / outcomes.OUTCOMES_PATH).read_text(encoding="utf-8"))
    assert record["outcomes"] == {"tests/audit/test_planted.py::test_good": outcome}
    assert record["complete"] is complete


@pytest.mark.usefixtures("no_runtime_l3")
def test_the_command_audits_the_newest_run_again(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = tmp_path / "benchmark" / "run_2"
    run_dir.mkdir(parents=True)
    (run_dir / "results.json").write_text(
        build_report().model_dump_json(by_alias=True),
        encoding="utf-8",
    )
    monkeypatch.setattr(reports, "latest_run_dir", lambda _category: run_dir)

    done = CliRunner().invoke(cli.app, ["audit"])

    assert done.exit_code == 0, done.output
    assert "audit of run_2: rung" in done.output
    assert "not asserted:" in done.output
    monkeypatch.setattr(reports, "latest_run_dir", lambda _category: None)
    assert CliRunner().invoke(cli.app, ["audit"]).exit_code == 2


def test_the_tests_of_one_category_say_nothing_about_a_run_of_another() -> None:
    found = _statuses(_record(), category="spectrafit_solo/run_2")
    assert (found["W4"], found["W6"], found["W2d"]) == ("skipped", "skipped", "pass")


@pytest.mark.parametrize(
    ("start", "end", "changed"),
    [
        pytest.param(("a", False), ("a", False), False, id="clean"),
        pytest.param(("a", True), ("a", False), True, id="restored-meanwhile"),
        pytest.param(("a", False), ("a", True), True, id="changed-meanwhile"),
        pytest.param(("a", False), ("b", False), True, id="other-commit-meanwhile"),
    ],
)
def test_files_are_looked_at_before_and_after(
    start: tuple[str, bool],
    end: tuple[str, bool],
    changed: bool,
) -> None:
    assert outcomes.changed_between(start, end) is changed


def test_a_session_that_only_sets_up_leaves_no_record(tmp_path: Path) -> None:
    done = _session(tmp_path, "--setup-only")
    assert done.returncode == 0, done.stdout + done.stderr
    assert not (tmp_path / outcomes.OUTCOMES_PATH).exists()


def test_a_session_that_breaks_off_leaves_no_older_record_standing(tmp_path: Path) -> None:
    assert _session(tmp_path).returncode == 0
    assert (tmp_path / outcomes.OUTCOMES_PATH).exists()
    (tmp_path / "tests" / "audit" / "test_broken.py").write_text(
        "import nowhere_at_all\n",
        encoding="utf-8",
    )
    assert _session(tmp_path).returncode == 2
    assert not (tmp_path / outcomes.OUTCOMES_PATH).exists()


def test_a_session_without_the_benchmark_package_runs_as_usual(tmp_path: Path) -> None:
    shadow = tmp_path / "shadow" / "oracles"
    shadow.mkdir(parents=True)
    (shadow / "__init__.py").write_text("raise ImportError\n", encoding="utf-8")
    done = _session(tmp_path, sources=str(shadow.parent))
    assert done.returncode == 0, done.stdout + done.stderr
    assert not (tmp_path / outcomes.OUTCOMES_PATH).exists()
