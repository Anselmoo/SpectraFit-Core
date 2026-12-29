"""The speed gate of GitLab takes the median of several timed fits, not a single one.

``run_suite`` times half as many fits as ``--reps`` asks for, so ``--reps 1`` and ``--reps 2``
both time each fit once. The number is read from the job and followed into the engine.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest
from oracles import engine

from tests.meta.test_develop_pytest_junit import _jobs

ROOT = Path(__file__).resolve().parents[2]


class _Reached(Exception):
    """The engine has asked for the timed fits; the benchmark itself need not run."""


def _timed_fits(reps: int, monkeypatch: pytest.MonkeyPatch) -> int:
    """How often the engine times each fit of the suite for ``--reps``."""
    seen: list[int] = []

    def stop(*_args: object, n_reps: int, **_options: object) -> None:
        seen.append(n_reps)
        raise _Reached

    monkeypatch.setattr(engine, "run_suite", stop)
    with pytest.raises(_Reached):
        engine.build_report(n_reps=reps, catalog=[], backends=[])
    return seen[0]


def _reps_of_the_job() -> int:
    script = "\n".join(_jobs()["build:report_html"]["script"])
    found = re.findall(r"^[^#\n]*oracles\.cli run --reps (\d+)", script, re.MULTILINE)
    assert len(found) == 1
    return int(found[0])


def test_the_gate_takes_the_median_of_an_odd_number_of_fits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timed = _timed_fits(_reps_of_the_job(), monkeypatch)
    assert timed >= 3
    assert timed % 2 == 1


def test_the_local_run_of_the_job_asks_for_the_same() -> None:
    tox = tomllib.loads((ROOT / ".gitlab/tox.toml").read_text(encoding="utf-8"))
    run = tox["env"]["report-html"]["commands"][0]
    assert run[run.index("--reps") + 1] == str(_reps_of_the_job())
