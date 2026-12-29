"""The credential-check schedule starts ``credentials:expiry`` and nothing else.

A schedule with ``CREDENTIAL_CHECK=true`` on ``main`` also matches every ``main``
and ``schedule`` rule, so a job with such a rule needs a ``when: never`` rule for it. The
checks evaluate the rules of every job, so a new job without the guard fails here.
A rule with ``changes:`` or ``exists:`` counts as started: GitLab treats
``changes:`` as true in every scheduled pipeline. The top-level ``workflow`` rules are
not evaluated: they create no pipeline while the branch has an open merge request.
"""

from __future__ import annotations

from typing import Any

import pytest

from tests.meta.test_develop_pytest_junit import _jobs, _Undecidable, job_when

_JOB = "credentials:expiry"
_SCHEDULES = ["credential schedule", "credential schedule on develop"]


def _present_jobs(jobs: dict[str, dict[str, Any]], pipeline: str) -> dict[str, str]:
    """Every job a pipeline contains, manual jobs included.

    Args:
        jobs (dict[str, dict[str, Any]]): All jobs of the configuration.
        pipeline (str): A key of ``PIPELINES``.

    Returns:
        dict[str, str]: Job name to its ``when``, or ``undecided`` when that
            depends on ``changes:`` or ``exists:``.
    """
    present: dict[str, str] = {}
    for name, job in jobs.items():
        try:
            when = job_when(job, pipeline)
        except _Undecidable:
            when = "undecided"
        if when is not None:
            present[name] = when
    return present


@pytest.mark.parametrize("pipeline", _SCHEDULES)
def test_only_the_expiry_check_is_in_the_schedule(pipeline: str) -> None:
    present = _present_jobs(_jobs(), pipeline)
    assert present.pop(_JOB, None) == "on_success"
    assert not present, f"these jobs would also be in the {pipeline}: {sorted(present)}"


def test_expiry_check_can_run_alone() -> None:
    """It needs no other job, and a real stage keeps GitLab from dropping the pipeline."""
    job = _jobs()[_JOB]
    assert job["needs"] == []
    assert job["stage"] not in {".pre", ".post"}


def test_expiry_check_stays_manual_on_main() -> None:
    assert job_when(_jobs()[_JOB], "main push") == "manual"
