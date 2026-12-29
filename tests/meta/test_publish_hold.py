"""Tests for the publish hold (scripts/publish_hold.py) and every place that honours it.

While ``PUBLISH_HOLD.md`` exists at the repository root, nothing may reach the
GitHub mirror: the module refuses, ``publish_sync.py`` and
``publish_snapshot.sh`` refuse before any network call, the pre-push guard
refuses every push to github.com, and the CI jobs never start on their own.
Each refusal is an exit 1 with the hold's text, never a silent skip.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS = _ROOT / "scripts"
_HOLD = _SCRIPTS / "publish_hold.py"
_SYNC = _SCRIPTS / "publish_sync.py"
_GUARD = _SCRIPTS / "guard_public_push.py"
_PUBLISH_YML = _ROOT / ".gitlab" / "70-publish.yml"

sys.path.insert(0, str(_SCRIPTS))

import publish_hold
from publish_exclusions import is_excluded

HOLD_TEXT = "Held until the owner decides to publish.\n"
GITHUB_URL = "https://github.com/example/mirror.git"
GITLAB_URL = "https://gitlab.example.org/example/primary.git"
ZERO = "0" * 40
JOBS = ("publish:github", "publish:github:fast", "publish:github:reset")


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "test@example.invalid")
    _git(tmp_path, "config", "user.name", "Test")
    (tmp_path / "README.md").write_text("hi\n")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "seed")
    return tmp_path


def _hold(repo: Path) -> None:
    (repo / publish_hold.HOLD_FILE).write_text(HOLD_TEXT)


def _clean_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if not k.startswith("PRE_COMMIT_")}


def _run(args: list[str], repo: Path, stdin: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        cwd=repo,
        input=stdin,
        capture_output=True,
        text=True,
        env=_clean_env(),
        check=False,
    )


# --- the module itself -------------------------------------------------------


def test_no_hold_means_no_refusal(repo: Path) -> None:
    assert publish_hold.refusal(repo, "x") is None
    result = _run([sys.executable, str(_HOLD), "the test"], repo)
    assert result.returncode == 0, result.stderr


def test_hold_refuses_with_its_own_text(repo: Path) -> None:
    _hold(repo)
    message = publish_hold.refusal(repo, "the test")
    assert message is not None
    assert "REFUSING the test" in message
    assert HOLD_TEXT.strip() in message
    result = _run([sys.executable, str(_HOLD), "the test"], repo)
    assert result.returncode == 1
    assert "REFUSING the test" in result.stderr


def test_hold_is_found_from_a_subdirectory(repo: Path) -> None:
    _hold(repo)
    sub = repo / "deep" / "er"
    sub.mkdir(parents=True)
    assert _run([sys.executable, str(_HOLD)], sub).returncode == 1


def test_hold_file_itself_is_never_published() -> None:
    assert is_excluded(publish_hold.HOLD_FILE)


# --- writers that honour it ---------------------------------------------------


def test_publish_sync_refuses_before_any_fetch(repo: Path) -> None:
    """With a hold the sync exits 1 on the hold, not on the (absent) remote."""
    _hold(repo)
    result = _run([sys.executable, str(_SYNC), "--remote", "nowhere", "--dry-run"], repo)
    assert result.returncode == 1
    assert "publish_hold: REFUSING" in result.stderr
    assert "FAILED to fetch" not in result.stdout + result.stderr


def test_publish_sync_without_hold_reaches_the_fetch(repo: Path) -> None:
    """Control for the test above: the same call without a hold gets to the fetch."""
    result = _run([sys.executable, str(_SYNC), "--remote", "nowhere", "--dry-run"], repo)
    assert result.returncode == 1
    assert "FAILED to fetch" in result.stdout + result.stderr


def test_publish_snapshot_refuses_before_the_token_smoke_test(repo: Path) -> None:
    _hold(repo)
    bash = shutil.which("bash")
    assert bash is not None
    scripts = repo / "scripts"
    scripts.mkdir()
    for name in ("publish_snapshot.sh", "publish_hold.py"):
        shutil.copy2(_SCRIPTS / name, scripts / name)
    result = _run([bash, str(scripts / "publish_snapshot.sh")], repo)
    assert result.returncode == 1
    assert "publish_hold: REFUSING" in result.stderr
    assert "Smoke-testing" not in result.stdout


def test_guard_refuses_any_github_push_while_held(repo: Path) -> None:
    _hold(repo)
    sha = _git(repo, "rev-parse", "HEAD")
    pushed = _run(
        [sys.executable, str(_GUARD), "mirror", GITHUB_URL],
        repo,
        f"refs/heads/main {sha} refs/heads/main {ZERO}\n",
    )
    assert pushed.returncode == 1
    assert "publish_hold: REFUSING" in pushed.stderr
    deleted = _run(
        [sys.executable, str(_GUARD), "mirror", GITHUB_URL],
        repo,
        f"(delete) {ZERO} refs/heads/old {sha}\n",
    )
    assert deleted.returncode == 1


def test_guard_still_allows_gitlab_while_held(repo: Path) -> None:
    _hold(repo)
    sha = _git(repo, "rev-parse", "HEAD")
    result = _run(
        [sys.executable, str(_GUARD), "primary", GITLAB_URL],
        repo,
        f"refs/heads/main {sha} refs/heads/main {ZERO}\n",
    )
    assert result.returncode == 0, result.stderr


# --- CI wiring ----------------------------------------------------------------


def _job_block(text: str, job: str) -> str:
    headers = [
        (m.start(), m.group(1))
        for m in re.finditer(r"^(?!#)([A-Za-z0-9_.:-]+):[ \t]*$", text, re.MULTILINE)
    ]
    for index, (start, name) in enumerate(headers):
        if name == job:
            end = headers[index + 1][0] if index + 1 < len(headers) else len(text)
            return text[start:end]
    raise AssertionError(f"job {job!r} not found")


_HOLD_RULE = (
    "    - if: '$CI_COMMIT_BRANCH == $CI_DEFAULT_BRANCH'\n"
    "      exists:\n"
    "        - PUBLISH_HOLD.md\n"
    "      when: manual\n"
    "      allow_failure: false\n"
)
_MAIN_RULE = "    - if: '$CI_COMMIT_BRANCH == $CI_DEFAULT_BRANCH'\n  script:\n"
_FIRST_ENTRY = '  script:\n    - |\n      python3 scripts/publish_hold.py "$CI_JOB_NAME"\n'


@pytest.mark.parametrize("job", JOBS)
def test_hold_rule_precedes_the_main_rule(job: str) -> None:
    """GitLab takes the first matching rule: the hold rule must come first."""
    block = _job_block(_PUBLISH_YML.read_text(encoding="utf-8"), job)
    assert _HOLD_RULE in block
    assert block.index(_HOLD_RULE) < block.index(_MAIN_RULE)


@pytest.mark.parametrize("job", JOBS)
def test_hold_check_is_the_first_script_entry(job: str) -> None:
    block = _job_block(_PUBLISH_YML.read_text(encoding="utf-8"), job)
    assert _FIRST_ENTRY in block


@pytest.mark.parametrize("job", JOBS)
def test_publish_jobs_only_ever_start_on_the_default_branch(job: str) -> None:
    """No publish job is created on `develop` (or any other branch, tag or MR):
    every rule that does not end in `when: never` requires the default branch."""
    block = _job_block(_PUBLISH_YML.read_text(encoding="utf-8"), job)
    rules = block.split("  rules:\n", 1)[1].split("  script:\n", 1)[0]
    entries = rules.split("    - if: ")[1:]
    assert entries
    for entry in entries:
        if "when: never" in entry:
            continue
        assert entry.startswith("'$CI_COMMIT_BRANCH == $CI_DEFAULT_BRANCH'"), entry
