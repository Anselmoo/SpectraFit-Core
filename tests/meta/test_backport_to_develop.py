"""The way back from GitHub: into ``develop``, as a draft, and never past the merge into ``main``.

``backport:github`` opens a draft merge request for the commits that were made on the mirror.
``guard:backport`` runs in the merge request of ``develop`` into the default branch and is red as
long as one of them is missing. Both are run here with the arguments of their jobs, against
throwaway repositories: a mirror with a commit of its own, and a GitLab with ``main`` and
``develop``. The GitLab API is a recorder, so nothing leaves the machine.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, NamedTuple

import pytest

from tests.meta import test_develop_pytest_junit as rules
from tests.meta.test_backport_from_github_script import (
    _SYNC_EMAIL,
    _commit,
    _FakeHttp,
    _git,
    _init_repo,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import backport_from_github as backport  # ty: ignore[unresolved-import]

_DEVELOP_TO_MAIN = {
    "CI_PIPELINE_SOURCE": "merge_request_event",
    "CI_MERGE_REQUEST_SOURCE_BRANCH_NAME": "develop",
    "CI_MERGE_REQUEST_TARGET_BRANCH_NAME": "main",
}


class _World(NamedTuple):
    """The repositories of one test.

    Attributes:
        checkout: What the job works in, a clone of GitLab with the mirror as remote ``github``.
        gitlab: The bare GitLab repository.
        native: The commit that was made on the mirror.
    """

    checkout: Path
    gitlab: Path
    native: str


def _arguments(job: str) -> list[str]:
    """The command line that a job gives to the script, without variables of the shell."""
    entries = [e for e in rules._jobs()[job]["script"] if "backport_from_github.py" in e]
    (entry,) = entries
    (line,) = [part for part in entry.splitlines() if "backport_from_github.py" in part]
    words = shlex.split(line)
    return words[words.index("scripts/backport_from_github.py") + 1 :]


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _World:
    """A mirror one commit ahead of the last sync, and a ``develop`` ahead of ``main``."""
    work = tmp_path / "work"
    _init_repo(work)
    synced = _commit(work, "f.txt", "one\n", "base")
    _git(work, "checkout", "-q", "-b", "develop")
    _commit(work, "g.txt", "new\n", "feat: work on develop")
    gitlab = tmp_path / "gitlab.git"
    _git(tmp_path, "clone", "-q", "--bare", str(work), str(gitlab))

    mirror = tmp_path / "mirror"
    _init_repo(mirror)
    message = f"sync: gitlab main\n\nGitLab-Commit: {synced}"
    _commit(mirror, "f.txt", "one\n", message, committer=_SYNC_EMAIL)
    native = _commit(mirror, "f.txt", "one\ntwo\n", "fix: made on GitHub")

    checkout = tmp_path / "checkout"
    _git(tmp_path, "clone", "-q", "-b", "develop", str(gitlab), str(checkout))
    _git(checkout, "config", "user.email", "test@example.invalid")
    _git(checkout, "config", "user.name", "Test")
    _git(checkout, "remote", "rename", "origin", "gitlab")
    _git(checkout, "remote", "add", "github", str(mirror))
    monkeypatch.chdir(checkout)
    monkeypatch.setenv("BACKPORT_TOKEN", "test-backport-token")
    monkeypatch.setenv("CI_SERVER_URL", "https://gitlab.example")
    monkeypatch.setenv("CI_PROJECT_ID", "1")
    monkeypatch.delenv("CI_REPOSITORY_URL", raising=False)
    return _World(checkout, gitlab, native)


def _run(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> int:
    monkeypatch.setattr(sys, "argv", ["backport_from_github.py", *arguments])
    return backport.main()


def _heads(repository: Path) -> dict[str, str]:
    lines = _git(
        repository,
        "for-each-ref",
        "--format=%(refname:short) %(objectname)",
        "refs/heads",
    )
    return dict(line.split() for line in lines.stdout.splitlines())


def _merge(world: _World, branch: str, into: str) -> None:
    """Merge a branch of GitLab as a maintainer does, with a merge commit."""
    _git(world.checkout, "fetch", "-q", "gitlab")
    _git(world.checkout, "checkout", "-q", "-B", into, f"gitlab/{into}")
    _git(world.checkout, "merge", "-q", "--no-ff", "-m", "merge", f"gitlab/{branch}")
    _git(world.checkout, "push", "-q", "gitlab", into)


# backport:github


def test_the_job_opens_a_draft_for_develop_and_merges_nothing(
    world: _World,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    http = _FakeHttp()
    monkeypatch.setattr(backport, "_http_request", http)
    before = _heads(world.gitlab)
    assert _run(monkeypatch, *_arguments("backport:github")) == 0

    (created,) = [data for method, url, data in http.calls if method == "POST" and data]
    assert created["target_branch"] == "develop"
    assert str(created["title"]).startswith("Draft: ")
    assert created["squash"] is False
    assert {method for method, _, _ in http.calls} == {"GET", "POST"}
    assert not [url for _, url, _ in http.calls if url.endswith("/merge")]
    assert not any("merge_when" in key or "auto_merge" in key for key in created)

    after = _heads(world.gitlab)
    branch = str(created["source_branch"])
    assert set(after) - set(before) == {branch}
    assert {name: after[name] for name in before} == before
    subjects = _git(world.gitlab, "log", "--format=%s", branch).stdout.splitlines()
    assert subjects == ["fix: made on GitHub", "feat: work on develop", "base"]


def test_the_job_has_the_whole_history() -> None:
    """In a shallow clone the note of an earlier backport would not be found."""
    for name in ("backport:github", "guard:backport"):
        assert rules._jobs()[name]["variables"]["GIT_DEPTH"] == "0", name


@pytest.mark.parametrize(
    ("variables", "when"),
    [
        ({"CI_COMMIT_BRANCH": "develop", "CI_PIPELINE_SOURCE": "push"}, "manual"),
        ({"CI_COMMIT_BRANCH": "develop", "CI_PIPELINE_SOURCE": "web"}, "manual"),
        (
            {
                "CI_COMMIT_BRANCH": "develop",
                "CI_PIPELINE_SOURCE": "schedule",
                "BACKPORT_GITHUB": "true",
            },
            "on_success",
        ),
        ({"CI_COMMIT_BRANCH": "main", "CI_PIPELINE_SOURCE": "push"}, None),
        ({"CI_COMMIT_BRANCH": "feat/example", "CI_PIPELINE_SOURCE": "push"}, None),
        (_DEVELOP_TO_MAIN, None),
        ({"CI_COMMIT_TAG": "v9.9.9", "CI_PIPELINE_SOURCE": "push"}, None),
    ],
)
def test_the_job_belongs_to_develop(
    variables: dict[str, str],
    when: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(rules.PIPELINES, "case", variables)
    assert rules.job_when(rules._jobs()["backport:github"], "case") == when


@pytest.mark.parametrize("source", ["schedule", "web", "api"])
@pytest.mark.parametrize("variable", [True, False])
def test_an_open_merge_request_of_develop_does_not_stop_the_schedule(
    source: str,
    variable: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GitLab creates no other branch pipeline for a branch with an open merge request."""
    case = {
        "CI_COMMIT_BRANCH": "develop",
        "CI_PIPELINE_SOURCE": source,
        "CI_OPEN_MERGE_REQUESTS": "group/project!1",
        **({"BACKPORT_GITHUB": "true"} if variable else {}),
    }
    monkeypatch.setitem(rules.PIPELINES, "case", case)
    workflow: dict[str, Any] = rules._load_config()["workflow"]
    assert rules.job_when(workflow, "case") == ("on_success" if variable else None)


def test_without_a_server_the_script_says_so(
    world: _World,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("CI_SERVER_URL")
    monkeypatch.setattr(backport, "_http_request", lambda *_a, **_k: pytest.fail("a request"))
    assert _run(monkeypatch, *_arguments("backport:github")) == 1
    out = capsys.readouterr().out
    assert "--mr-host" in out
    assert "CI_SERVER_URL" in out


def test_the_script_names_no_server() -> None:
    text = (ROOT / "scripts/backport_from_github.py").read_text(encoding="utf-8")
    assert set(re.findall(r"https?://([\w.-]+)", text)) == {"github.com"}


# guard:backport


def _check(monkeypatch: pytest.MonkeyPatch, ref: str) -> int:
    """Run the check as the job does, with ``ref`` as the commit of the merge request."""
    arguments = _arguments("guard:backport")
    place = arguments.index("--check") + 1
    assert arguments[place].startswith("$")
    return _run(monkeypatch, *arguments[:place], ref, *arguments[place + 1 :])


def test_the_check_is_red_until_the_backport_is_on_develop(
    world: _World,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    before = _heads(world.gitlab)
    assert _check(monkeypatch, "gitlab/develop") == 1
    out = capsys.readouterr().out
    assert world.native[:10] in out
    assert "fix: made on GitHub" in out
    assert "backport:github" in out
    assert _heads(world.gitlab) == before, "the check changes nothing"

    http = _FakeHttp()
    monkeypatch.setattr(backport, "_http_request", http)
    assert _run(monkeypatch, *_arguments("backport:github")) == 0
    (created,) = [data for method, _, data in http.calls if method == "POST" and data]
    _git(world.checkout, "fetch", "-q", "gitlab")
    assert _check(monkeypatch, "gitlab/develop") == 1, "an open draft is not enough"

    _merge(world, str(created["source_branch"]), "develop")
    assert _check(monkeypatch, "gitlab/develop") == 0
    _merge(world, "develop", "main")
    assert _check(monkeypatch, "gitlab/main") == 0


def test_a_commit_on_main_alone_does_not_count_for_develop(
    world: _World,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _git(world.checkout, "fetch", "-q", "github")
    _git(world.checkout, "checkout", "-q", "-B", "main", "gitlab/main")
    _git(world.checkout, "cherry-pick", "-x", world.native)
    assert _check(monkeypatch, "main") == 0
    assert _check(monkeypatch, "gitlab/develop") == 1


def test_the_check_is_green_without_work_on_the_mirror(
    world: _World,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mirror = world.checkout.parent / "mirror"
    _git(mirror, "reset", "-q", "--hard", "HEAD~1")
    assert _check(monkeypatch, "gitlab/develop") == 0


@pytest.mark.parametrize("defect", ["no trailer", "unknown commit", "unknown ref", "no mirror"])
def test_the_check_is_red_when_it_cannot_tell(
    world: _World,
    defect: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mirror = world.checkout.parent / "mirror"
    ref = "gitlab/develop"
    match defect:
        case "no trailer":
            _git(mirror, "checkout", "-q", "--orphan", "other")
            _git(mirror, "commit", "-q", "-m", "plain")
            _git(mirror, "branch", "-q", "-M", "main")
        case "unknown commit":
            _git(mirror, "config", "user.email", _SYNC_EMAIL)
            _git(
                mirror,
                "commit",
                "-q",
                "--allow-empty",
                "-m",
                f"sync\n\nGitLab-Commit: {'b' * 40}",
            )
            _commit(mirror, "h.txt", "x\n", "fix: later")
        case "unknown ref":
            ref = "nowhere"
        case _:
            _git(world.checkout, "remote", "set-url", "github", str(mirror) + "-gone")
    assert _check(monkeypatch, ref) == 1
    assert "backport_from_github:" in capsys.readouterr().out


@pytest.mark.parametrize("other", ["--open-mr", "--squash"])
def test_the_check_excludes_the_other_modes(
    world: _World,
    other: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(SystemExit):
        _run(monkeypatch, "--check", "HEAD", other)


@pytest.mark.parametrize(
    ("change", "runs"),
    [
        ({}, True),
        ({"CI_MERGE_REQUEST_TARGET_BRANCH_NAME": "develop"}, False),
        ({"CI_MERGE_REQUEST_SOURCE_BRANCH_NAME": "feat/example"}, False),
        ({"CI_PIPELINE_SOURCE": "push"}, False),
        ({"CI_IMAGE_REBUILD": "true"}, False),
    ],
)
def test_the_check_runs_for_the_merge_of_develop_into_main(
    change: dict[str, str],
    runs: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(rules.PIPELINES, "case", {**_DEVELOP_TO_MAIN, **change})
    job = rules._jobs()["guard:backport"]
    assert (rules.job_when(job, "case") == "on_success") is runs
    assert not job.get("allow_failure")
    assert not any(rule.get("allow_failure") for rule in job["rules"])
    assert job["needs"] == []


@pytest.mark.parametrize("app", [True, False], ids=["app key", "no app key"])
def test_the_check_reads_the_mirror_with_or_without_the_app(tmp_path: Path, app: bool) -> None:
    """A merge request pipeline has protected variables only between protected branches."""
    (script,) = rules._jobs()["guard:backport"]["script"]
    (tmp_path / "python3").write_text(
        '#!/bin/sh\ncase "$*" in\n*github_app_token*) echo token;;\n'
        '*) echo "$@"; echo "count=${GIT_CONFIG_COUNT:-0}";;\nesac\n',
        encoding="utf-8",
    )
    (tmp_path / "python3").chmod(0o755)
    env = {"PATH": f"{tmp_path}:/usr/bin:/bin", "CI_COMMIT_SHA": "a" * 40}
    if app:
        env["GITHUB_APP_PRIVATE_KEY"] = "key.pem"
    done = subprocess.run(
        ["bash", "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert f"--check {'a' * 40}" in done.stdout
    assert f"count={int(app)}" in done.stdout
    merged = subprocess.run(
        ["bash", "-c", script],
        env={**env, "CI_MERGE_REQUEST_SOURCE_BRANCH_SHA": "b" * 40},
        capture_output=True,
        text=True,
        check=False,
    )
    assert f"--check {'b' * 40}" in merged.stdout, "the merged result also holds main"


def _quoting(world: _World, committer: str) -> str:
    """Another commit on the mirror, whose text ends with the line of the last sync."""
    mirror = world.checkout.parent / "mirror"
    synced = _git(world.gitlab, "rev-parse", "main").stdout.strip()
    message = f"fix: made on GitHub too\n\nAfter the sync:\n\nGitLab-Commit: {synced}"
    return _commit(mirror, "h.txt", "new\n", message, committer=committer)


@pytest.mark.parametrize("committer", ["noreply@github.com", _SYNC_EMAIL], ids=["github", "forged"])
def test_a_commit_that_quotes_the_line_of_a_sync_is_not_lost(
    world: _World,
    committer: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A pull request text ends up in the commit. Neither it nor the commit before may disappear.

    The committer says who made the commit. Whoever can push to the mirror can write another name
    there, so the content counts as well: a sync has no file that its GitLab commit does not have.
    """
    quoting = _quoting(world, committer)
    assert _check(monkeypatch, "gitlab/develop") == 1
    out = capsys.readouterr().out
    assert world.native[:10] in out
    assert quoting[:10] in out


def test_a_branch_of_the_mirror_keeps_a_commit_that_quotes_the_line(
    world: _World,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mirror = world.checkout.parent / "mirror"
    _git(mirror, "checkout", "-q", "-b", "topic")
    quoting = _quoting(world, "noreply@github.com")
    _run(monkeypatch, "--github-branch", "topic")
    assert quoting[:10] in capsys.readouterr().out


def test_a_sync_commit_inside_a_merge_is_not_left_out(
    world: _World,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The sync lands on the first-parent line. What a merge brings along is work on the mirror."""
    mirror = world.checkout.parent / "mirror"
    synced = _git(world.gitlab, "rev-parse", "main").stdout.strip()
    _git(mirror, "checkout", "-q", "-b", "topic", "HEAD~1")
    (mirror / "f.txt").unlink()
    message = f"looks like a sync\n\nGitLab-Commit: {synced}"
    env = {**os.environ, "GIT_COMMITTER_EMAIL": _SYNC_EMAIL}
    _git(mirror, "commit", "-q", "-a", "-m", message, env=env)
    inside = _git(mirror, "rev-parse", "HEAD").stdout.strip()
    _git(mirror, "checkout", "-q", "main")
    _git(mirror, "merge", "-q", "--no-ff", "-s", "ours", "-m", "merge topic", "topic")
    assert _check(monkeypatch, "gitlab/develop") == 1
    assert inside[:10] in capsys.readouterr().out
