"""The backport schedule starts ``backport:github`` and nothing else.

A schedule with ``BACKPORT_GITHUB=true`` matches every rule for its branch and every
``schedule`` rule. Without a ``when: never`` rule for the variable it would start the whole
pipeline of ``develop`` and the deep benchmark as well. The rules of every job are evaluated, so
a new job without the guard fails here. A rule with ``changes:`` counts as started, because
GitLab treats it as true in every scheduled pipeline.
"""

from __future__ import annotations

import pytest

from tests.meta import test_develop_pytest_junit as rules
from tests.meta.test_gitlab_credential_schedule import _present_jobs

_JOB = "backport:github"


def _schedule(branch: str, source: str = "schedule") -> dict[str, str]:
    """The variables of a pipeline with the backport variable, with the mirror jobs switched on."""
    return {
        "CI_COMMIT_BRANCH": branch,
        "CI_PIPELINE_SOURCE": source,
        "BACKPORT_GITHUB": "true",
        "PUBLISH_GITHUB": "true",
    }


@pytest.mark.parametrize("branch", ["main", "develop", "release/v0.2.0", "topic"])
def test_only_the_backport_is_in_the_schedule(branch: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """It works for ``develop`` and with its tokens, so on any other branch nothing runs."""
    monkeypatch.setitem(rules.PIPELINES, "backport", _schedule(branch))
    present = _present_jobs(rules._jobs(), "backport")
    assert present.pop(_JOB, None) == ("on_success" if branch == "develop" else None)
    assert not present, f"these jobs would also be in the schedule on {branch}: {sorted(present)}"


@pytest.mark.parametrize("source", ["web", "api"])
def test_no_other_job_follows_the_variable_when_started_by_hand(
    source: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(rules.PIPELINES, "backport", _schedule("develop", source))
    assert set(_present_jobs(rules._jobs(), "backport")) <= {_JOB}


@pytest.mark.parametrize("variable", ["CI_IMAGE_REBUILD", "CREDENTIAL_CHECK", "MUTATION_TESTS"])
def test_the_backport_gives_way_to_the_other_schedules(
    variable: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(rules.PIPELINES, "both", {**_schedule("develop"), variable: "true"})
    assert _JOB not in _present_jobs(rules._jobs(), "both")


def test_the_backport_can_run_alone() -> None:
    job = rules._jobs()[_JOB]
    assert job["needs"] == []
    assert job["stage"] not in {".pre", ".post"}
