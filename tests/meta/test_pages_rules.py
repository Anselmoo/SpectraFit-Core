"""The job ``pages`` runs on the default branch only.

A deploy replaces the whole published site, so a pipeline of another branch would put the
unfinished state of that branch in its place, whoever or whatever started it.
"""

from __future__ import annotations

import pytest

from tests.meta import test_develop_pytest_junit as rules

_SCHEDULE_VARIABLES = ["CI_IMAGE_REBUILD", "CREDENTIAL_CHECK", "MUTATION_TESTS", "BACKPORT_GITHUB"]


def _when(monkeypatch: pytest.MonkeyPatch, **variables: str) -> str | None:
    """How ``pages`` enters a pipeline with these variables."""
    monkeypatch.setitem(rules.PIPELINES, "case", variables)
    return rules.job_when(rules._jobs()["pages"], "case")


@pytest.mark.parametrize("source", ["push", "web", "schedule", "api"])
def test_pages_runs_in_every_pipeline_of_the_default_branch(
    source: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _when(monkeypatch, CI_COMMIT_BRANCH="main", CI_PIPELINE_SOURCE=source) == "on_success"


@pytest.mark.parametrize("branch", ["develop", "feat/example", "release/v1.0.0"])
@pytest.mark.parametrize("source", ["push", "web", "schedule", "api"])
def test_pages_never_runs_on_another_branch(
    branch: str,
    source: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _when(monkeypatch, CI_COMMIT_BRANCH=branch, CI_PIPELINE_SOURCE=source) is None


@pytest.mark.parametrize(
    "variables",
    [
        {"CI_PIPELINE_SOURCE": "merge_request_event"},
        {"CI_PIPELINE_SOURCE": "push", "CI_COMMIT_TAG": "v9.9.9"},
        {"CI_PIPELINE_SOURCE": "web", "CI_COMMIT_TAG": "v9.9.9"},
        {"CI_PIPELINE_SOURCE": "schedule", "CI_COMMIT_TAG": "v9.9.9"},
    ],
)
def test_pages_never_runs_without_a_branch(
    variables: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _when(monkeypatch, **variables) is None


@pytest.mark.parametrize("variable", _SCHEDULE_VARIABLES)
@pytest.mark.parametrize("branch", ["main", "develop"])
@pytest.mark.parametrize("source", ["schedule", "web"])
def test_pages_stays_out_of_every_special_schedule(
    variable: str,
    branch: str,
    source: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    variables = {"CI_COMMIT_BRANCH": branch, "CI_PIPELINE_SOURCE": source, variable: "true"}
    assert _when(monkeypatch, **variables) is None
