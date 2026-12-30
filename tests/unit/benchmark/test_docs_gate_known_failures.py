"""The docs gate (homepage proof strip and performance page) applies the known-failure list.

``docs/_render_benchmark_summary.py`` recomputes the run's default gate from
``manifest.json`` with the list in :mod:`oracles.known_failures`: listed cases that
regress are shown as known failures with their case id and failure class, and every
other regression still fails the gate. The issue field of an entry never reaches the
rendered output. All manifests here are synthetic.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st
from oracles.cli import GateThresholds, build_gate_report
from oracles.known_failures import KNOWN_FAILURES, KnownFailure

SHIPPED_IDS = ["CX-014", "CX-015", "CX-017", "CX-020", "OF-008"]
RENDERER_PATH = Path(__file__).resolve().parents[3] / "docs" / "_render_benchmark_summary.py"


def _load_renderer() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_render_benchmark_summary", RENDERER_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


renderer = _load_renderer()


def _manifest(
    regression_ids: list[str],
    *,
    geomean: float = 17.49,
    max_dr2: float = 1.0e-5,
    nonfinite: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "run_id": "2026-01-01_run_001",
        "date": "2026-01-01",
        "n_cases": 160,
        "baseline_solver_id": "lmfit",
        "geomean_speedup_vs_baseline": geomean,
        "spectrafit_win_rate": 0.8,
        "max_abs_delta_r2": max_dr2,
        "regressions": len(regression_ids),
        "regression_case_ids": regression_ids,
        "nonfinite_dr2_case_ids": nonfinite or [],
        "gate_state": "fail" if regression_ids else "pass",
    }


NIST = {"passed": 22, "total": 22, "digits": 6.4959}
CALIBRATION = {"passed": True, "coverage": 0.6916, "nominal": 0.6827}


def _hero(
    manifest: dict[str, Any],
    gate: Any,
    *,
    nist: dict[str, Any] | None = NIST,
    bars: dict[str, Any] | None = CALIBRATION,
) -> str:
    accuracy = renderer.accuracy_view(
        manifest,
        gate,
        nist=nist and renderer.NistView(**nist),
        error_bars=bars and renderer.ErrorBarView(**bars),
    )
    return renderer._format_hero_proof(manifest, gate, accuracy)


def _render_both(manifest: dict[str, Any], *, ci_runner: bool = False) -> tuple[str, str]:
    gate = renderer.gate_view(manifest)
    hero = _hero(manifest, gate)
    page = renderer._format_summary(manifest, {}, gate, ci_runner=ci_runner)
    return hero, page


def test_shipped_list_holds_exactly_the_five_cases() -> None:
    assert [kf.case_id for kf in KNOWN_FAILURES] == SHIPPED_IDS


def test_gate_passes_with_exactly_the_five_listed_cases_regressing() -> None:
    manifest = _manifest(list(SHIPPED_IDS))
    gate = renderer.gate_view(manifest)
    assert gate.state == "pass"
    assert gate.regressions == 0
    assert [row.case_id for row in gate.known_failures] == SHIPPED_IDS
    assert [row.failure_class for row in gate.known_failures] == [
        kf.failure_class for kf in KNOWN_FAILURES
    ]

    hero, page = _render_both(manifest)
    assert "Accuracy check passed" in hero
    assert "5 of 160 cases are" in hero
    assert "'performance/' | url }}#known-failures" in hero
    assert "✅ **PASS**" in page
    assert "| Regressions | 0 |" in page
    assert "| Known failures | 5 |" in page
    for kf in KNOWN_FAILURES:
        assert f"| `{kf.case_id}` | `{kf.failure_class}` |" in page


def test_docs_verdict_matches_the_benchmark_gate_kernel() -> None:
    for regression_ids in ([], list(SHIPPED_IDS), [*SHIPPED_IDS, "OF-001"], ["OF-001"]):
        manifest = _manifest(regression_ids)
        expected = build_gate_report(manifest, GateThresholds())
        gate = renderer.gate_view(manifest)
        assert gate.state == expected.overall
        assert gate.regressions == len(expected.regression_ids)


@given(
    listed=st.lists(st.sampled_from(SHIPPED_IDS), unique=True),
    others=st.lists(
        st.from_regex(r"[A-Z]{2}-[0-9]{3}", fullmatch=True).filter(
            lambda cid: cid not in SHIPPED_IDS,
        ),
        min_size=1,
        max_size=5,
        unique=True,
    ),
)
def test_any_unlisted_regression_fails_the_gate(listed: list[str], others: list[str]) -> None:
    manifest = _manifest([*listed, *others])
    gate = renderer.gate_view(manifest)
    assert gate.state == "fail"
    assert gate.regressions == len(others)
    assert [row.case_id for row in gate.known_failures] == [
        cid for cid in SHIPPED_IDS if cid in listed
    ]
    hero, page = _render_both(manifest)
    assert "Accuracy check failed" in hero
    assert f"<strong>New failures:</strong> {len(others)} of 160 cases" in hero
    assert "❌ **FAIL**" in page
    assert f"| Regressions | {len(others)} |" in page


@given(listed=st.lists(st.sampled_from(SHIPPED_IDS), unique=True))
def test_listed_regressions_alone_never_fail_the_gate(listed: list[str]) -> None:
    gate = renderer.gate_view(_manifest(listed))
    assert gate.state == "pass"
    assert gate.regressions == 0
    assert len(gate.known_failures) == len(listed)


@pytest.mark.parametrize(
    "overrides",
    [
        {"geomean": 0.5},
        {"max_dr2": 1.0e-2},
        {"nonfinite": ["EZ-001"]},
    ],
    ids=["speed", "accuracy", "nonfinite-accuracy"],
)
def test_speed_and_accuracy_failures_still_fail(overrides: dict[str, Any]) -> None:
    gate = renderer.gate_view(_manifest(list(SHIPPED_IDS), **overrides))
    assert gate.state == "fail"
    assert gate.regressions == 0
    assert len(gate.known_failures) == len(SHIPPED_IDS)


def test_no_known_failure_metric_without_listed_regressions() -> None:
    hero, page = _render_both(_manifest([]))
    assert "known to fail" not in hero
    assert "| Known failures | 0 |" in page
    assert "## Known failures" not in page


@pytest.mark.parametrize("count", range(1, len(SHIPPED_IDS) + 1))
def test_known_failure_metric_agrees_in_number(count: int) -> None:
    listed = SHIPPED_IDS[:count]
    hero, _ = _render_both(_manifest(listed))
    assert f"{count} of 160 cases {'is' if count == 1 else 'are'} <a " in hero


def test_known_failures_section_states_the_removal_rule_and_the_report_html_caveat() -> None:
    _, page = _render_both(_manifest(list(SHIPPED_IDS)))
    section = " ".join(page.split("## Known failures", 1)[1].split())
    assert "An entry is removed from the list when its removal condition holds." in section
    assert ("The interactive report (report.html) counts in the same way.") in section
    assert "no longer fails" not in section


def test_manifest_without_case_ids_keeps_the_stored_verdict() -> None:
    manifest = _manifest(list(SHIPPED_IDS))
    del manifest["regression_case_ids"]
    gate = renderer.gate_view(manifest)
    assert gate.state == "fail"
    assert gate.regressions == len(SHIPPED_IDS)
    assert gate.known_failures == []


def test_issue_and_removal_condition_never_rendered_for_shipped_entries() -> None:
    hero, page = _render_both(_manifest(list(SHIPPED_IDS)), ci_runner=True)
    for kf in KNOWN_FAILURES:
        for text in (hero, page):
            assert kf.issue not in text
            assert kf.removal_condition not in text


def test_issue_field_never_rendered_for_any_entry() -> None:
    entry = KnownFailure(
        case_id="ZZ-999",
        issue="ISSUE-SENTINEL-not-for-rendering",
        failure_class="stationary_refused_by_gate",
        removal_condition="REMOVAL-SENTINEL-not-for-rendering",
    )
    manifest = _manifest(["ZZ-999"])
    gate = renderer.gate_view(manifest, (entry,))
    assert gate.state == "pass"
    hero = _hero(manifest, gate)
    page = renderer._format_summary(manifest, {}, gate, ci_runner=True)
    assert "ZZ-999" in page
    for text in (hero, page):
        assert "ISSUE-SENTINEL" not in text
        assert "REMOVAL-SENTINEL" not in text
    assert "`stationary_refused_by_gate`" in page
    assert set(type(gate.known_failures[0]).model_fields) == {"case_id", "failure_class"}


def test_speed_figures_labelled_as_ci_runner_measurements_only_in_ci() -> None:
    manifest = _manifest(list(SHIPPED_IDS))
    _, page_ci = _render_both(manifest, ci_runner=True)
    assert "| Geomean speedup vs. `lmfit` (measured on a CI runner) | 17.49× |" in page_ci
    assert "Timings were measured on a CI runner" in page_ci

    _, page_local = _render_both(manifest, ci_runner=False)
    assert "CI runner" not in page_local


def test_the_home_page_shows_accuracy_and_no_speed_or_ids() -> None:
    """The verdict comes from the four checks; the speed cannot change it."""
    manifest = _manifest(list(SHIPPED_IDS), geomean=0.5)
    gate = renderer.gate_view(manifest)
    assert gate.state == "fail", "the gate also checks the speed"
    hero = _hero(manifest, gate)
    assert "Accuracy check passed" in hero
    assert "22 of 22 certified datasets, to 6 digits or more" in hero
    assert "1.0&nbsp;&times;&nbsp;10<sup>&minus;5</sup> at most" in hero
    assert "69.2% of the values within one, 68.3% expected" in hero
    for hidden in ("Gate", "geomean", "faster", "0.50", manifest["run_id"], *SHIPPED_IDS):
        assert hidden not in hero


@pytest.mark.parametrize(
    ("manifest", "kwargs", "expected"),
    [
        (_manifest([], max_dr2=1.0e-2), {}, "failed"),
        (_manifest([], nonfinite=["EZ-001"]), {}, "failed"),
        (_manifest(["EZ-001"]), {}, "failed"),
        (_manifest([]), {"nist": NIST | {"passed": 21}}, "failed"),
        (_manifest([]), {"bars": CALIBRATION | {"passed": False}}, "failed"),
        (_manifest([]), {"nist": None}, "not known"),
        (_manifest([]), {"bars": None}, "not known"),
        (_manifest(["EZ-001"]), {"bars": None}, "failed"),
    ],
    ids=["r2", "nonfinite", "new-failure", "nist", "bars", "no-nist", "no-bars", "both"],
)
def test_each_check_decides_the_accuracy(
    manifest: dict[str, Any],
    kwargs: dict[str, Any],
    expected: str,
) -> None:
    hero = _hero(manifest, renderer.gate_view(manifest), **kwargs)
    assert f"Accuracy check {expected}</span>" in hero


def test_the_comparison_with_nist_is_read_from_the_run(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    assert renderer.nist_view(path) is None
    datasets = [{"passed": True, "minSigFigs": 9.1}, {"passed": False, "minSigFigs": 3.2}]
    results = {"trustBlock": {"nistValidation": {"datasets": datasets}}}
    (tmp_path / "results.json").write_text(json.dumps(results))
    assert renderer.nist_view(path) == renderer.NistView(passed=1, total=2, digits=3.2)
    (tmp_path / "results.json").write_text(json.dumps({"trustBlock": {}}))
    assert renderer.nist_view(path) is None


@pytest.mark.parametrize(
    ("environ", "expected"),
    [
        ({"CI": "true"}, True),
        ({"CI": "TRUE"}, True),
        ({"CI": "false"}, False),
        ({"CI": ""}, False),
        ({}, False),
    ],
    ids=["true", "upper-case", "false", "empty", "unset"],
)
def test_running_in_ci_reads_the_ci_variable(environ: dict[str, str], expected: bool) -> None:
    assert renderer.running_in_ci(environ) is expected


def test_running_in_ci_defaults_to_the_process_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CI", "true")
    assert renderer.running_in_ci() is True
    monkeypatch.delenv("CI")
    assert renderer.running_in_ci() is False


def test_a_failed_check_of_the_error_bars_fails_the_gate(tmp_path: Path) -> None:
    """The gate counts this check, and the page and the home page name it as the reason."""
    manifest = _manifest([])
    path = tmp_path / "manifest.json"
    assert renderer.error_bar_view(path) is None, "a run without results.json has no result"

    calibration = {"passed": False, "skipped": False, "coverage": 0.6361, "nominal": 0.6827}
    results = tmp_path / "results.json"
    results.write_text(json.dumps({"inference": {"calibration": calibration}}))
    failed = renderer.error_bar_view(path)
    assert renderer.statistics_failed(path)
    assert renderer.gate_view(manifest).state == "pass"
    gate = renderer.gate_view(manifest, failed_check=True)
    assert gate.state == "fail"
    page = renderer._format_summary(manifest, {}, gate, error_bars=failed)
    assert "| Gate (speed, accuracy, regressions, error bars) | ❌ **FAIL** |" in page
    accuracy = renderer.accuracy_view(manifest, gate, error_bars=failed)
    hero = renderer._format_hero_proof(manifest, gate, accuracy)
    assert "Accuracy check failed" in hero
    assert "63.6% of the values within one, 68.3% expected" in hero
    assert "❌ **FAIL**: 63.6% of the values within one error bar, 68.3% expected" in page
    unknown = renderer._format_summary(manifest, {}, renderer.gate_view(manifest))
    assert "| Check of the error bars | no result available |" in unknown
    assert "| Gate (speed, accuracy, regressions) | ✅ **PASS** |" in unknown

    results.write_text(json.dumps({"inference": {"calibration": calibration | {"skipped": True}}}))
    assert renderer.error_bar_view(path) is None
    assert not renderer.results_missing(path)
    assert not renderer.statistics_failed(path), "a skipped check does not count"


@pytest.mark.parametrize("state", ["pass", "fail"])
def test_a_failed_check_of_the_speed_over_the_cases_fails_the_gate(
    tmp_path: Path,
    state: str,
) -> None:
    record = {"passed": state == "pass", "skipped": False}
    (tmp_path / "results.json").write_text(json.dumps({"inference": {"speedInference": record}}))
    failed = renderer.statistics_failed(tmp_path / "manifest.json")
    assert renderer.gate_view(_manifest([]), failed_check=failed).state == state


def test_a_failed_check_fails_a_manifest_without_case_ids() -> None:
    manifest = _manifest([])
    del manifest["regression_case_ids"]
    assert renderer.gate_view(manifest, failed_check=True).state == "fail"


def test_a_missing_results_file_is_named_on_both_pages(tmp_path: Path) -> None:
    """Without the file the check is unknown, which must not look like a passed one."""
    manifest = _manifest([])
    assert renderer.results_missing(tmp_path / "manifest.json")
    gate = renderer.gate_view(manifest)
    assert "the `results.json` of the run was missing" in (
        renderer._format_summary(manifest, {}, gate, no_results=True)
    )
    accuracy = renderer.accuracy_view(manifest, gate)
    hero = renderer._format_hero_proof(manifest, gate, accuracy)
    assert "Accuracy check not known" in hero
    assert "<strong>Error bars:</strong> result missing" in hero
    rows = renderer._format_summary(manifest, {}, gate, no_results=True, accuracy=accuracy)
    assert "| not known, a result is missing |" in rows


@pytest.mark.parametrize(
    ("made_with", "words"),
    [("1.0", None), ("0.9", "version 0.9"), (None, "an earlier version")],
)
def test_a_run_of_another_version_gets_no_verdict(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    made_with: str | None,
    words: str | None,
) -> None:
    """A case that was repaired since is off the list, and an old run would show it as new."""
    monkeypatch.setattr(renderer, "version", lambda _: "1.0")
    monkeypatch.setattr(renderer, "_render_figures", lambda _: {})
    monkeypatch.setattr(renderer, "PAGE_PATH", tmp_path / "page" / "index.md")
    monkeypatch.setattr(renderer, "HERO_PROOF_PATH", tmp_path / "hero" / "proof.html")
    manifest = _manifest(["EZ-001", *SHIPPED_IDS])
    if made_with:
        manifest["engine_version"] = made_with
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    page, hero = (p.read_text(encoding="utf-8") for p in renderer.render(str(path)))
    if words is None:
        assert "Accuracy check failed" in hero
        assert "| Regressions | 1 |" in page
        return
    assert "Accuracy check not run yet" in hero
    assert f"made with {words}" in hero
    assert f"not judged, the run was made with {words} |" in page
    for verdict in ("failed", "FAIL", "PASS", "New failures", "Regressions |", "known-failures"):
        assert verdict not in hero + page
    assert "17.49×" in page, "the measured numbers stay"


def test_a_run_keeps_the_version_of_its_engine() -> None:
    from importlib.metadata import version

    from oracles.reports import engine_version

    assert engine_version() == version("spectrafit-core")


def test_the_docs_get_every_file_that_the_page_reads() -> None:
    root = RENDERER_PATH.parents[1]
    text = (root / ".github" / "workflows" / "benchmark.yml").read_text(encoding="utf-8")
    upload = text.partition("name: benchmark-report-latest")[2].partition("retention-days")[0]
    for name in ("report.html", "manifest.json", "results.json"):
        assert f".spectrafit_reports/benchmark/**/{name}" in upload
