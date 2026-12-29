"""The mutation tests start by hand or by their own schedule, and in no other way.

A run takes hours on shared runners. The checks evaluate the rules of every job, as
those of the credential schedule do.
"""

from __future__ import annotations

from typing import Any

import pytest

from tests.meta import test_develop_pytest_junit as rules
from tests.meta.test_gitlab_credential_schedule import _present_jobs
from tests.meta.test_mutants_plan import mp

_START = "mutants:start"
_SCHEDULES = {
    f"mutation schedule on {branch}": {
        "CI_COMMIT_BRANCH": branch,
        "CI_PIPELINE_SOURCE": "schedule",
        "MUTATION_TESTS": "true",
        "PUBLISH_GITHUB": "true",
    }
    for branch in ("main", "develop")
}
_BY_HAND = [
    "develop push",
    "develop web",
    "develop api",
    "main push",
    "feature push",
    "merge request",
]
_NEVER = [
    "develop schedule",
    "tag",
    "image rebuild schedule",
    "credential schedule",
    "credential schedule on develop",
]


@pytest.fixture(scope="module")
def jobs() -> dict[str, dict[str, Any]]:
    """All jobs of the merged configuration."""
    return rules._jobs()


def _mutation_jobs(jobs: dict[str, dict[str, Any]]) -> set[str]:
    """Every job that has to do with the mutation tests.

    Args:
        jobs (dict[str, dict[str, Any]]): All jobs.

    Returns:
        set[str]: Those named for them, and any other whose definition runs them.
    """
    return {
        name
        for name, job in jobs.items()
        if name.startswith("mutants:") or "mutants" in str(job.get("script"))
    }


def test_every_kind_of_pipeline_is_checked(jobs: dict[str, dict[str, Any]]) -> None:
    assert {*_BY_HAND, *_NEVER} == set(rules.PIPELINES)
    assert _mutation_jobs(jobs) == {_START, "mutants:plan", "mutants:shard", "mutants:summary"}


@pytest.mark.parametrize("pipeline", _BY_HAND)
def test_no_mutation_job_starts_by_itself(jobs: dict[str, dict[str, Any]], pipeline: str) -> None:
    present = _present_jobs(jobs, pipeline)
    assert present.get(_START) == "manual"
    for name in _mutation_jobs(jobs) - {_START}:
        # `always` would start the job although the manual one was never played.
        assert present.get(name) == "on_success", name
        assert _START in rules._needed_jobs(jobs, name), name


@pytest.mark.parametrize("pipeline", _NEVER)
def test_no_mutation_job_is_in_any_other_pipeline(
    jobs: dict[str, dict[str, Any]],
    pipeline: str,
) -> None:
    assert not _mutation_jobs(jobs) & set(_present_jobs(jobs, pipeline))


@pytest.mark.parametrize("pipeline", _SCHEDULES)
def test_the_mutation_schedule_starts_the_mutation_jobs_only(
    jobs: dict[str, dict[str, Any]],
    pipeline: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(rules.PIPELINES, pipeline, _SCHEDULES[pipeline])
    assert _present_jobs(jobs, pipeline) == dict.fromkeys(_mutation_jobs(jobs), "on_success")


@pytest.mark.parametrize("variable", ["CI_IMAGE_REBUILD", "CREDENTIAL_CHECK"])
@pytest.mark.parametrize("source", ["schedule", "web"])
def test_the_other_schedules_win_over_the_mutation_tests(
    jobs: dict[str, dict[str, Any]],
    source: str,
    variable: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    both = {**_SCHEDULES["mutation schedule on main"], "CI_PIPELINE_SOURCE": source}
    monkeypatch.setitem(rules.PIPELINES, "both", {**both, variable: "true"})
    assert not _mutation_jobs(jobs) & set(_present_jobs(jobs, "both"))


def test_a_mutation_schedule_on_a_tag_has_no_job(
    jobs: dict[str, dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GitLab creates no pipeline without a job; ``mutants:start`` alone would be green."""
    tag = {"CI_COMMIT_TAG": "v9.9.9", "CI_PIPELINE_SOURCE": "schedule", "MUTATION_TESTS": "true"}
    monkeypatch.setitem(rules.PIPELINES, "mutation schedule on a tag", tag)
    assert not _present_jobs(jobs, "mutation schedule on a tag")


def test_the_manual_job_does_not_block_a_pipeline(jobs: dict[str, dict[str, Any]]) -> None:
    manual = [rule for rule in jobs[_START]["rules"] if rule.get("when") == "manual"]
    assert manual
    assert all(rule["allow_failure"] is True for rule in manual)


def test_the_summary_runs_after_a_red_shard_and_decides(jobs: dict[str, dict[str, Any]]) -> None:
    """Only a job that may fail lets the next one run, by hand as in the schedule."""
    assert jobs["mutants:shard"]["allow_failure"] is True
    assert jobs["mutants:shard"]["artifacts"]["when"] == "always"
    assert {need["job"] for need in jobs["mutants:summary"]["needs"]} == {
        "mutants:plan",
        "mutants:shard",
    }
    for name in ("mutants:plan", "mutants:summary"):
        assert not jobs[name].get("allow_failure"), name


def test_the_plan_knows_the_number_of_jobs(jobs: dict[str, dict[str, Any]]) -> None:
    assert jobs["mutants:shard"]["parallel"] == mp.RUN_SHARDS
