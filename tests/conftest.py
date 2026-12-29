"""Shared pytest fixtures for the spectrafit-core test suite.

Determinism is guaranteed per-test by explicit `np.random.default_rng(seed)` calls,
not a global seed. The previous autouse `enforce_test_seed` fixture only did
`os.environ.setdefault("SPECTRAFIT_TEST_SEED", ...)`, which nothing in the codebase
reads — a no-op — so it was removed.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from oracles.audit.outcomes import TestOutcome

_AUDIT_OUTCOMES: dict[str, TestOutcome] = {}
_SESSION_START = pytest.StashKey[tuple[float, tuple[str | None, bool]]]()
_DEFAULT_MARKS = ("", "not slow and not bench")


def pytest_sessionstart(session: pytest.Session) -> None:
    """Note when the session began and on which files; the audit compares both with its run."""
    config = session.config
    if hasattr(config, "workerinput"):
        return
    try:
        from oracles.audit.outcomes import tree_state
    except ImportError:  # the tests of the package alone run without the benchmark
        return
    config.stash[_SESSION_START] = (time.time(), tree_state(config.rootpath))


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    """Collect the outcomes of the audit tests, also those of workers."""
    if not report.nodeid.startswith("tests/audit/"):
        return
    if report.when != "call" and report.passed:
        return  # a set-up that worked has tested nothing
    try:
        from oracles.audit.outcomes import worst_outcome
    except ImportError:  # as above: without the benchmark there is no audit
        return

    known = _AUDIT_OUTCOMES.get(report.nodeid)
    _AUDIT_OUTCOMES[report.nodeid] = worst_outcome(known, report.outcome)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Leave the record that the audit reads, whether or not a test failed."""
    config = session.config
    if _SESSION_START not in config.stash:
        return
    if not _AUDIT_OUTCOMES:
        if exitstatus not in (0, 1, 5):  # broken off: what an earlier session left is no answer
            (config.rootpath / ".pytest_cache" / "audit-tests.json").unlink(missing_ok=True)
        return
    from oracles.audit.outcomes import (
        OUTCOMES_PATH,
        AuditTestRecord,
        changed_between,
        tree_state,
    )

    picked = (
        config.option.keyword
        or config.option.markexpr not in _DEFAULT_MARKS
        or config.option.deselect
        or getattr(config.option, "lf", False)
        or getattr(config.option, "stepwise", False)
        or config.option.ignore
        or config.option.ignore_glob
        or any("::" in str(arg) for arg in config.args)
    )
    started, files = config.stash[_SESSION_START]
    record = AuditTestRecord(
        commit=files[0],
        changed_files=changed_between(files, tree_state(config.rootpath)),
        started_unix=started,
        complete=not picked and exitstatus in (0, 1) and not session.shouldfail,
        outcomes=_AUDIT_OUTCOMES,
    )
    path = config.rootpath / OUTCOMES_PATH
    path.parent.mkdir(exist_ok=True)
    path.write_text(record.model_dump_json(indent=1), encoding="utf-8")


_MEASURE_MEMORY = '''
def held_bytes():
    """Memory that this process holds now; elsewhere than on Linux the most it has held."""
    return _memory("VmRSS:")

def peak_bytes():
    """The most memory that this process has held."""
    return _memory("VmHWM:")

def _memory(field):
    import resource, sys
    if sys.platform == "linux":
        with open("/proc/self/status", encoding="ascii") as status:
            return 1024 * int(status.read().split(field)[1].split()[0])
    unit = 1 if sys.platform == "darwin" else 1024
    return unit * resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
'''


@pytest.fixture
def measure_memory() -> str:
    """Source for the start of a script that measures its own memory.

    It defines ``held_bytes()`` and ``peak_bytes()``; what a call needs is the peak after it less what was held
    before it. On Linux ``ru_maxrss`` does not serve: a new process begins with the
    peak of the one that started it, here the test run. A growth below that peak reads as 0, and a test of a limit
    passes whatever the script takes. ``VmHWM`` begins anew with the program.
    """
    return _MEASURE_MEMORY
