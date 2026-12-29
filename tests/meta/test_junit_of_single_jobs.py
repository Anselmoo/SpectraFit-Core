"""Tests that only one CI job runs leave a JUnit report, and that job keeps it.

``test:rust:ode`` alone tests the feature ``ode``, and one step of ``test:rust`` alone tests
``spectrafit-types`` with the feature ``schema``. The reports a job has to keep are read from
its commands: every nextest profile writes ``target/nextest/<profile>/junit.xml``, and
``--junitxml`` names a file of pytest. ``scripts/check_ode_crate.sh`` also runs where nextest
or its configuration is missing, so the script runs here with a ``cargo`` that only
writes down how it was called.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import pytest

from tests.meta.test_develop_pytest_junit import _jobs

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/check_ode_crate.sh"
CONFIG = ".gitlab/nextest.toml"

#: Every report of the two jobs.
REPORTS = {
    "test:rust": {"target/nextest/ci/junit.xml", "target/nextest/ci-schema/junit.xml"},
    "test:rust:ode": {
        "target/nextest/ci-ode/junit.xml",
        "target/nextest/ci-ode-models/junit.xml",
        "target/nextest/ci-ode-solver/junit.xml",
        "target/pytest-ode/junit.xml",
    },
}

#: What has to be tested with the feature ``ode``, and the profile that reports it.
ODE_TESTS = {
    "ci-ode": "-p spectrafit-ode --tests",
    "ci-ode-models": "-p spectrafit-models --features ode --test kinetic_ode",
    "ci-ode-solver": "-p spectrafit-solver --features ode --test kinetic_ode",
}
ODE_DOCTESTS = "test --locked -p spectrafit-ode --doc"

_FAKE_CARGO = """#!/usr/bin/env bash
echo "$*" >> "$CALLS"
case "$*" in
  "nextest --version") exit "$NO_NEXTEST" ;;
  *"--prefix none"*) echo "nalgebra v0.33.0" ;;
  tree*"--features ode"*) echo "diffsol v0.1.0" ;;
esac
"""


def _commands(job: str) -> str:
    """The commands of a job and of the scripts it starts, without comment lines."""
    text = "\n".join(_jobs()[job]["script"])
    for name in re.findall(r"\bbash (scripts/\S+\.sh)", text):
        text += "\n" + (ROOT / name).read_text(encoding="utf-8")
    return "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))


def _written(job: str) -> list[str]:
    """The path of every report that the commands of a job write."""
    commands = _commands(job)
    profiles = re.findall(r"(?:--profile|run_tests) ([a-z][\w-]*)", commands)
    return [f"target/nextest/{profile}/junit.xml" for profile in profiles] + re.findall(
        r"--junitxml=(\S+)",
        commands,
    )


def _calls(tmp_path: Path, *, nextest: bool, config: bool) -> list[str]:
    """Run the script with a fake ``cargo`` and return the arguments of each call."""
    (tmp_path / "bin").mkdir()
    fake = tmp_path / "bin/cargo"
    fake.write_text(_FAKE_CARGO, encoding="utf-8")
    fake.chmod(0o755)
    if config:
        (tmp_path / ".gitlab").mkdir()
        shutil.copy(ROOT / CONFIG, tmp_path / CONFIG)
    calls = tmp_path / "calls"
    env = os.environ | {
        "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}",
        "CALLS": str(calls),
        "NO_NEXTEST": "0" if nextest else "101",
    }
    subprocess.run(["bash", str(SCRIPT)], cwd=tmp_path, env=env, check=True, capture_output=True)
    return calls.read_text(encoding="utf-8").splitlines()


@pytest.mark.parametrize("job", list(REPORTS))
def test_each_report_is_written_once(job: str) -> None:
    written = _written(job)
    assert len(written) == len(set(written)), "one report would overwrite another"
    assert set(written) == REPORTS[job]


@pytest.mark.parametrize("job", list(REPORTS))
def test_the_job_keeps_every_report_for_30_days(job: str) -> None:
    artifacts: dict[str, Any] = _jobs()[job]["artifacts"]
    assert set(artifacts["paths"]) == REPORTS[job]
    assert set(artifacts["reports"]["junit"]) == REPORTS[job]
    assert artifacts["when"] == "always"
    assert artifacts["expire_in"] == "30 days"


def test_no_report_of_one_job_has_the_path_of_another() -> None:
    assert REPORTS["test:rust"].isdisjoint(REPORTS["test:rust:ode"])


def test_every_profile_reports_and_runs_all_tests() -> None:
    profiles = tomllib.loads((ROOT / CONFIG).read_text(encoding="utf-8"))["profile"]
    used = {
        path.split("/")[2] for paths in REPORTS.values() for path in paths if "/nextest/" in path
    }
    assert set(profiles) == used
    expected = {"fail-fast": False, "junit": {"path": "junit.xml"}}
    assert {name: profile for name, profile in profiles.items() if profile != expected} == {}


@pytest.mark.parametrize("job", list(REPORTS))
def test_nextest_is_installed_before_it_is_used(job: str) -> None:
    script = "\n".join(_jobs()[job]["script"])
    first = min(
        script.index(word) for word in ("cargo nextest", "check_ode_crate.sh") if word in script
    )
    assert 0 <= script.find("bash scripts/install_cargo_nextest.sh") < first


def test_the_schema_step_runs_tests_and_doctests() -> None:
    commands = [line.strip() for line in _commands("test:rust").splitlines()]
    tested = "-p spectrafit-types --features schema"
    assert f"cargo nextest run {tested} --config-file {CONFIG} --profile ci-schema" in commands
    assert f"cargo test {tested} --doc --quiet" in commands


def test_the_ode_script_reports_with_nextest(tmp_path: Path) -> None:
    calls = _calls(tmp_path, nextest=True, config=True)
    for profile, tested in ODE_TESTS.items():
        run = f"nextest run --config-file {CONFIG} --profile {profile} --locked {tested}"
        assert calls.count(run) == 1
    assert [call for call in calls if call.startswith("test ")] == [ODE_DOCTESTS]


@pytest.mark.parametrize(("nextest", "config"), [(False, True), (True, False), (False, False)])
def test_the_ode_script_runs_the_same_tests_without_nextest(
    tmp_path: Path,
    nextest: bool,
    config: bool,
) -> None:
    calls = _calls(tmp_path, nextest=nextest, config=config)
    expected = [f"test --locked {tested}" for tested in ODE_TESTS.values()]
    assert sorted(call for call in calls if call.startswith("test ")) == sorted(
        [*expected, ODE_DOCTESTS],
    )
    assert [call for call in calls if call.startswith("nextest run")] == []


def test_the_python_script_writes_the_form_of_the_python_job() -> None:
    """``xunit1`` keeps the file of a test, which its node id needs."""
    script = (ROOT / "scripts/check_ode_python.sh").read_text(encoding="utf-8")
    words = shlex.split(script.split("uv run --no-sync pytest ", 1)[1].replace("\\\n", " "))
    assert "--junitxml=target/pytest-ode/junit.xml" in words
    assert words[words.index("-o") + 1] == "junit_family=xunit1"
    assert "-o junit_family=xunit1" in _commands("test:python:pytest")
