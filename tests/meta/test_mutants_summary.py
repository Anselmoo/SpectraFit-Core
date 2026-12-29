"""Tests for scripts/mutants_summary.py, on made-up output of cargo-mutants 27.1.0."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import mutants_summary as ms

CRATE = "spectrafit-a"
MIXED = ["CaughtMutant", "CaughtMutant", "MissedMutant", "Timeout", "Unviable"]
OTHERS = ["CaughtMutant", "MissedMutant", "CaughtMutant", "Unviable"]
PLAN = {"crate": CRATE, "part": 2, "parts": 3, "mutants": 27, "shards": ["2/6", "3/6"]}
"""Of 27 mutants dealt out to 6 shards, shard 2 gets five and shard 3 gets four."""


def _mutant(number: int, crate: str = CRATE) -> dict[str, Any]:
    """One mutant as cargo-mutants writes it.

    Args:
        number (int): Line of the mutant, which makes its name unique.
        crate (str): Its package.

    Returns:
        dict[str, Any]: The entry of ``mutants.json``.
    """
    file = f"crates/{crate}/src/lib.rs"
    start, end = {"line": number, "column": 5}, {"line": number, "column": 9}
    return {
        "name": f"{file}:{number}:5: replace area -> f64 with 0.0",
        "package": crate,
        "file": file,
        "function": {
            "function_name": "area",
            "return_type": "-> f64",
            "span": {"start": start, "end": end},
        },
        "span": {"start": start, "end": end},
        "replacement": "0.0",
        "genre": "FnValue",
    }


def _phase(name: str, status: object) -> dict[str, Any]:
    """One phase of an outcome.

    Args:
        name (str): ``Build`` or ``Test``.
        status (object): ``process_status``.

    Returns:
        dict[str, Any]: The entry of ``phase_results``.
    """
    return {"phase": name, "duration": 1.5, "process_status": status, "argv": ["cargo", "test"]}


def _run(directory: Path, summaries: list[str], first: int = 1) -> Path:
    """Write the ``mutants.out`` of a finished run.

    Args:
        directory (Path): Where to put it.
        summaries (list[str]): Outcome of each mutant.
        first (int): Line of the first mutant.

    Returns:
        Path: The ``mutants.out``.
    """
    out = directory / "mutants.out"
    out.mkdir(parents=True)
    mutants = [_mutant(number) for number in range(first, first + len(summaries))]
    outcomes: list[dict[str, Any]] = [
        {
            "scenario": "Baseline",
            "summary": "Success",
            "log_path": "log/baseline.log",
            "diff_path": None,
            "phase_results": [_phase("Build", "Success"), _phase("Test", "Success")],
        },
    ]
    for mutant, summary in zip(mutants, summaries, strict=True):
        outcomes.append(
            {
                "scenario": {"Mutant": mutant},
                "summary": summary,
                "log_path": "log/one.log",
                "diff_path": "diff/one.diff",
                "phase_results": [_phase("Build", "Success"), _phase("Test", {"Failure": 101})],
            },
        )
    report = {
        "outcomes": outcomes,
        "total_mutants": len(mutants),
        "missed": summaries.count("MissedMutant"),
        "caught": summaries.count("CaughtMutant"),
        "timeout": summaries.count("Timeout"),
        "unviable": summaries.count("Unviable"),
        "success": 0,
        "start_time": "2026-12-05T09:38:10.661819987Z",
        "end_time": "2026-12-05T09:42:01.6901906Z",
        "cargo_mutants_version": "27.1.0",
    }
    (out / "mutants.json").write_text(json.dumps(mutants))
    (out / "outcomes.json").write_text(json.dumps(report))
    return out


def _shard(out: Path, target: Path, shard: str = "0/1", status: int = 0) -> int:
    """Run the subcommand ``shard``.

    Args:
        out (Path): The ``mutants.out``.
        target (Path): The ``shard.json`` to write.
        shard (str): ``k/n``.
        status (int): Exit status of cargo-mutants.

    Returns:
        int: The exit code.
    """
    return ms.main(
        [
            "shard",
            f"--crate={CRATE}",
            f"--shard={shard}",
            f"--cargo-status={status}",
            f"--mutants-out={out}",
            f"--json={target}",
        ],
    )


@pytest.mark.parametrize("status", [0, 2, 3])
def test_a_finished_run_is_counted_and_survivors_do_not_fail_it(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    status: int,
) -> None:
    assert _shard(_run(tmp_path, MIXED), tmp_path / "shard.json", status=status) == 0
    record = json.loads((tmp_path / "shard.json").read_text())
    assert record["broken"] is None
    assert record["cargo_mutants_version"] == "27.1.0"
    assert record["counts"] == {"killed": 2, "survived": 1, "timeout": 1, "no_tests": 1}
    assert record["survived"] == [_mutant(3)["name"]]
    assert record["timeout"] == [_mutant(4)["name"]]
    printed = capsys.readouterr().out
    assert "| spectrafit-a 0/1 | 2 | 1 | 1 | 1 | complete |" in printed
    assert f"survived: {_mutant(3)['name']}" in printed


def test_the_table_says_what_the_counts_mean(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _shard(_run(tmp_path, MIXED), tmp_path / "shard.json")
    printed = capsys.readouterr().out
    assert "no tests: the mutant does not compile" in printed
    assert "code behind another feature counts as\nsurvived" in printed


def _stop(report: dict[str, Any]) -> None:
    report["end_time"] = None


def _drop(report: dict[str, Any]) -> None:
    report["outcomes"].pop()


def _fail_baseline(report: dict[str, Any]) -> None:
    report["outcomes"][0]["summary"] = "Failure"


def _lose_baseline(report: dict[str, Any]) -> None:
    report["outcomes"].pop(0)


def _unknown_outcome(report: dict[str, Any]) -> None:
    report["outcomes"][1]["summary"] = "Skipped"


def _other_crate(report: dict[str, Any]) -> None:
    report["outcomes"][1]["scenario"]["Mutant"] = _mutant(1, "spectrafit-b")


def _wrong_total(report: dict[str, Any]) -> None:
    report["missed"] = 0


def _other_layout(report: dict[str, Any]) -> None:
    del report["unviable"]


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        (_stop, "stopped after 5 of 5 mutants"),
        (_drop, "stopped after 4 of 5 mutants"),
        (_fail_baseline, "without a mutant ended with 'Failure'"),
        (_lose_baseline, "without a mutant ended with None"),
        (_unknown_outcome, "unknown outcome 'Skipped'"),
        (_other_crate, "belongs to spectrafit-b"),
        (_wrong_total, "but outcomes.json states"),
        (_other_layout, "unknown layout"),
    ],
)
def test_a_run_whose_numbers_cannot_be_trusted_is_broken(
    tmp_path: Path,
    damage: Callable[[dict[str, Any]], None],
    reason: str,
) -> None:
    out = _run(tmp_path, MIXED)
    report = json.loads((out / "outcomes.json").read_text())
    damage(report)
    (out / "outcomes.json").write_text(json.dumps(report))
    assert _shard(out, tmp_path / "shard.json") == 1
    record = json.loads((tmp_path / "shard.json").read_text())
    assert reason in record["broken"]
    assert "counts" not in record


@pytest.mark.parametrize("status", [1, 4, 124, 137])
def test_an_error_of_cargo_mutants_or_the_time_limit_is_broken(tmp_path: Path, status: int) -> None:
    assert _shard(_run(tmp_path, MIXED), tmp_path / "shard.json", status=status) == 1
    record = json.loads((tmp_path / "shard.json").read_text())
    assert record["broken"] == f"cargo-mutants ended with exit status {status}"


def test_a_run_without_output_or_without_mutants_is_broken(tmp_path: Path) -> None:
    assert _shard(tmp_path / "nowhere", tmp_path / "shard.json") == 1
    assert "cannot read" in json.loads((tmp_path / "shard.json").read_text())["broken"]
    assert _shard(_run(tmp_path, []), tmp_path / "shard.json") == 1
    assert "no mutant" in json.loads((tmp_path / "shard.json").read_text())["broken"]


@pytest.fixture
def reports(tmp_path: Path) -> Path:
    """The directory of results with both planned shards of `PLAN`, complete."""
    directory = tmp_path / "reports"
    for shard, summaries, first in (("2/6", MIXED, 1), ("3/6", OTHERS, 11)):
        own = directory / shard.replace("/", "-of-")
        assert _shard(_run(own, summaries, first), own / "shard.json", shard) == 0
    return directory


def _total(reports: Path) -> tuple[int, dict[str, Any]]:
    """Run the subcommand ``total`` for `PLAN`.

    Args:
        reports (Path): The directory of results.

    Returns:
        tuple[int, dict[str, Any]]: The exit code and the JSON written.
    """
    plan, target = reports.parent / "plan.json", reports.parent / "summary.json"
    plan.write_text(json.dumps(PLAN))
    code = ms.main(["total", f"--plan={plan}", f"--reports={reports}", f"--json={target}"])
    return code, json.loads(target.read_text())


def test_total_adds_the_planned_shards(reports: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, summary = _total(reports)
    assert code == 0
    assert summary["broken"] is None
    assert summary["counts"] == {"killed": 4, "survived": 2, "timeout": 1, "no_tests": 2}
    assert len(summary["survived"]) == 2
    assert (summary["part"], summary["parts"], summary["mutants"]) == (2, 3, 27)
    assert "| spectrafit-a, part 2 of 3 | 4 | 2 | 1 | 2 | complete |" in capsys.readouterr().out


def _remove(own: Path) -> None:
    (own / "shard.json").unlink()


def _stopped(own: Path) -> None:
    assert _shard(own / "mutants.out", own / "shard.json", "3/6", 124) == 1


def _cut_off(own: Path) -> None:
    text = (own / "shard.json").read_text()
    (own / "shard.json").write_text(text[: len(text) // 2])


def _no_counts(own: Path) -> None:
    (own / "shard.json").write_text(json.dumps({"crate": CRATE, "shard": "3/6", "broken": None}))


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        (_remove, "shard 3/6: 0 results"),
        (_stopped, "shard 3/6: cargo-mutants ended with exit status 124"),
        (_cut_off, "shard 3/6: 0 results"),
        (_no_counts, "shard 3/6: 0 results"),
    ],
)
def test_a_lost_shard_fails_the_run_and_keeps_the_table_of_the_others(
    reports: Path,
    capsys: pytest.CaptureFixture[str],
    damage: Callable[[Path], None],
    reason: str,
) -> None:
    damage(reports / "3-of-6")
    capsys.readouterr()
    code, summary = _total(reports)
    assert code == 1
    assert reason in summary["broken"]
    assert summary["counts"] == {"killed": 2, "survived": 1, "timeout": 1, "no_tests": 1}
    printed = capsys.readouterr().out
    assert "| shard 2/6 | 2 | 1 | 1 | 1 | complete |" in printed
    assert "| shard 3/6 | - | - | - | - | BROKEN: " in printed


def test_a_shard_with_two_results_is_broken(reports: Path) -> None:
    (reports / "again").mkdir()
    (reports / "again" / "shard.json").write_text((reports / "3-of-6" / "shard.json").read_text())
    code, summary = _total(reports)
    assert code == 1
    assert summary["broken"] == "shard 3/6: 2 results"
    assert summary["counts"]["killed"] == 2


@pytest.mark.parametrize("change", [{"shard": "4/6"}, {"crate": "spectrafit-b"}])
def test_a_result_that_was_not_planned_is_broken(reports: Path, change: dict[str, str]) -> None:
    record = json.loads((reports / "3-of-6" / "shard.json").read_text())
    (reports / "other").mkdir()
    (reports / "other" / "shard.json").write_text(json.dumps(record | change))
    code, summary = _total(reports)
    assert code == 1
    assert summary["broken"].startswith("not planned: ")
    assert summary["counts"]["killed"] == 4


def test_a_shard_with_another_number_of_mutants_than_planned_is_broken(
    reports: Path,
) -> None:
    own = reports / "3-of-6"
    again = _run(own / "again", OTHERS[:3], 11)
    assert _shard(again, own / "shard.json", "3/6") == 0
    code, summary = _total(reports)
    assert code == 1
    assert summary["broken"] == "shard 3/6: 3 mutants, planned were 4"
    assert summary["counts"]["killed"] == 2


def test_two_shards_with_the_same_mutants_are_broken(reports: Path) -> None:
    own = reports / "3-of-6"
    again = _run(own / "again", OTHERS, 5)  # line 5 is the last mutant of the other shard
    assert _shard(again, own / "shard.json", "3/6") == 0
    code, summary = _total(reports)
    assert code == 1
    assert summary["broken"] == (
        "shard 2/6: 1 mutants also in another shard; shard 3/6: 1 mutants also in another shard"
    )
    assert summary["counts"]["killed"] == 0


def test_a_plan_without_a_shard_is_broken(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(PLAN, "shards", [])
    code, summary = _total(tmp_path / "reports")
    assert code == 1
    assert summary["broken"] == "the plan has no shard"


def test_no_result_at_all_is_broken(tmp_path: Path) -> None:
    code, summary = _total(tmp_path / "reports")
    assert code == 1
    assert summary["broken"] == "shard 2/6: 0 results; shard 3/6: 0 results"


def test_a_missing_plan_is_an_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = ms.main(["total", f"--plan={tmp_path / 'plan.json'}", "--reports=x", "--json=y"])
    assert code == 1
    assert "cannot read" in capsys.readouterr().err
