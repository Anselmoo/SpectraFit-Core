"""What the audit tests of the repository did, for the wires that rest on them.

Some wires repeat no computation; they say that a test holds. For that they need to know
that the test ran, that it passed, and that it ran on the code of the benchmark run and
after it. The test session writes this record (see ``tests/conftest.py``), also when every test
passed. Anything the record does not prove is unknown, never passed.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

OUTCOMES_PATH = Path(".pytest_cache/audit-tests.json")
"""Where the test session leaves its record, relative to the root of the repository."""

AUDIT_TESTS = "tests/audit/"
"""Start of the ids of the tests that go into the record."""

_WORST = ("passed", "skipped", "failed")

TestOutcome = Literal["passed", "skipped", "failed"]
TestState = Literal["passed", "failed", "unknown"]


class AuditTestRecord(BaseModel):
    """Outcomes of one test session."""

    model_config = ConfigDict(extra="forbid")

    commit: str | None
    """Full id of the commit the session ran on; None outside a repository."""
    changed_files: bool
    """Whether tracked files differed from that commit when the session began or ended."""
    started_unix: float
    """When the session began, in seconds."""
    complete: bool
    """False when tests were picked by name or the session was cut short."""
    outcomes: dict[str, TestOutcome]
    """Worst outcome over setup, call and teardown, by test id."""


class BenchmarkRun(BaseModel):
    """The run a record is held against."""

    model_config = ConfigDict(extra="forbid")

    commit: str | None
    """Commit of the run as its report names it, possibly shortened."""
    changed_files: bool | None
    """Whether tracked files differed from it; None when the report does not say."""
    finished_unix: float | None


def worst_outcome(first: TestOutcome | None, second: TestOutcome) -> TestOutcome:
    """Return the worse of two outcomes of the same test."""
    if first is None:
        return second
    return max(first, second, key=_WORST.index)


def tree_state(root: Path | None = None) -> tuple[str | None, bool]:
    """Return the checked-out commit and whether tracked files differ from it."""

    def _git(*args: str) -> str | None:
        try:
            done = subprocess.run(
                ["git", *args],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    commit = _git("rev-parse", "HEAD")
    changed = _git("status", "--porcelain", "--untracked-files=no")
    return commit, changed is None or bool(changed)


def changed_between(start: tuple[str | None, bool], end: tuple[str | None, bool]) -> bool:
    """Whether files differed from the commit at one of two times, or the commit moved."""
    return start[1] or end[1] or start[0] != end[0]


def read_record(path: Path | None = None) -> AuditTestRecord | None:
    """Read the record; None when there is none or it cannot be read."""
    try:
        text = (path or OUTCOMES_PATH).read_text(encoding="utf-8")
        return AuditTestRecord.model_validate_json(text)
    except (OSError, UnicodeDecodeError, ValidationError):
        return None


def why_not_usable(record: AuditTestRecord | None, run: BenchmarkRun | None) -> str | None:
    """Say why a record proves nothing about a run, or None when it can be used."""
    if record is None:
        return "no record of the audit tests"
    if run is None or not run.commit or run.finished_unix is None or run.changed_files is None:
        return "the run does not name its commit, the state of its files or its end"
    if run.changed_files:
        return "the run was made on files that differ from its commit"
    if record.commit is None or not record.commit.startswith(run.commit):
        return "the audit tests ran on another commit than the run"
    if record.changed_files:
        return "the audit tests ran on files that differ from the commit"
    if record.started_unix < run.finished_unix:
        return "the audit tests began before this run had ended"
    return None


def state_of(record: AuditTestRecord, fragment: str) -> TestState:
    """State of the tests whose id contains ``fragment``.

    One failure is a failure. ``passed`` needs a complete session in which every such test ran
    and passed; a skipped test has checked nothing.
    """
    found = {outcome for test, outcome in record.outcomes.items() if fragment in test}
    if "failed" in found:
        return "failed"
    return "passed" if found == {"passed"} and record.complete else "unknown"
