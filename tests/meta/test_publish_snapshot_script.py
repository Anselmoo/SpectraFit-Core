"""Static/structural checks for scripts/publish_snapshot.sh.

This script performs real network calls (GitHub API smoke test) and real,
destructive git-remote operations (rrt git publish-snapshot). None of that
can be meaningfully unit-tested without either hitting the real network or
mocking so heavily the test would verify nothing but "the mock was called".

Most tests are deliberately limited to what's genuinely checkable without a
network call. The last ones run the script in a throwaway repository, with
stand-ins for ``curl``, for ``uvx`` (which pushes to a local bare repository
as rrt does) and for the purge of the Actions runs. Actual end-to-end behavior can only be verified by triggering
the manual publish:github job in a real GitLab pipeline — see the design
spec's testing plan.
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import check_export as ce

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "publish_snapshot.sh"


def test_script_exists_and_is_executable() -> None:
    assert _SCRIPT.exists(), f"expected {_SCRIPT} to exist"
    mode = _SCRIPT.stat().st_mode
    assert mode & stat.S_IXUSR, f"{_SCRIPT} must be executable (chmod +x)"


def test_script_is_valid_bash_syntax() -> None:
    bash = shutil.which("bash")
    assert bash is not None, "bash must be on PATH to syntax-check the script"
    result = subprocess.run(
        [bash, "-n", str(_SCRIPT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_script_smoke_tests_github_token_before_any_destructive_action() -> None:
    text = _SCRIPT.read_text(encoding="utf-8")
    smoke_idx = text.find("api.github.com/repos/Anselmoo/SpectraFit-Core")
    remote_idx = text.find("git remote add github")
    assert smoke_idx != -1, "expected a GITHUB_TOKEN smoke-test curl call"
    assert remote_idx != -1, "expected a `git remote add github` line"
    assert smoke_idx < remote_idx, (
        "the GITHUB_TOKEN smoke test must run BEFORE `git remote add github` "
        "so a bad token aborts before any destructive git action"
    )


def test_script_pins_rrt_to_exact_version() -> None:
    text = _SCRIPT.read_text(encoding="utf-8")
    assert "repo-release-tools==1.11.2" in text, (
        "rrt must be pinned via --from 'repo-release-tools==1.11.2', not @latest"
    )


def test_script_calls_the_exclusion_removal_script() -> None:
    text = _SCRIPT.read_text(encoding="utf-8")
    assert "publish_remove_excluded.py" in text


def test_script_calls_the_actions_purge_script() -> None:
    text = _SCRIPT.read_text(encoding="utf-8")
    assert "purge_github_actions_runs.py" in text


def test_purge_call_does_not_abort_the_script_on_failure() -> None:
    """The purge runs after set -euo pipefail; a purge failure (expected pre-scope-
    grant) must not abort the script after the publish itself already succeeded."""
    text = _SCRIPT.read_text(encoding="utf-8")
    purge_idx = text.find("purge_github_actions_runs.py")
    assert purge_idx != -1
    # The purge invocation line (or its continuation) must be followed by `|| echo`
    # so a non-zero exit doesn't propagate under `set -e`.
    snippet = text[purge_idx : purge_idx + 200]
    assert "|| echo" in snippet


def test_script_uses_yes_i_know_flag() -> None:
    text = _SCRIPT.read_text(encoding="utf-8")
    assert "--yes-i-know-this-overwrites-remote-history" in text


def test_remote_add_calls_are_idempotent() -> None:
    """Both remote-add lines must tolerate the remote already existing —
    publish:github:fast adds the `github` remote itself before calling this
    shared script."""
    text = _SCRIPT.read_text(encoding="utf-8")
    for line in text.splitlines():
        if line.strip().startswith("git remote add"):
            assert "|| true" in line, f"expected idempotent remote-add, got: {line}"


_SETTINGS = """
identity = "spectrafit-core-sync[bot] <334580965+spectrafit-core-sync[bot]@users.noreply.github.com>"
[patterns]
host = ['bigbox']
reference = ['CASE-']
repository = ['hidden-project']
program = ['SpectroPro']
"""
_RRT = """#!/usr/bin/env bash
set -e
while [ "$1" != --message ]; do shift; done
git checkout -q --orphan snapshot
git add -u
git commit -q -m "$2"
git push -q --force "$MIRROR" snapshot:main
"""


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _reset(
    tmp_path: Path,
    files: dict[str, str],
    later: dict[str, str] | None = None,
    staged: bool = False,
) -> tuple[subprocess.CompletedProcess[str], Path]:
    """Run the script on a repository; return its result and the bare mirror.

    ``files`` are in the commit. ``later`` is written after it and not committed.
    """
    repo, mirror, programs = tmp_path / "repo", tmp_path / "mirror.git", tmp_path / "bin"
    _git(tmp_path, "init", "-q", "--bare", "-b", "main", str(mirror))
    _git(tmp_path, "init", "-q", "-b", "main", str(repo))
    (repo / "scripts").mkdir()
    programs.mkdir()
    for name in (
        "publish_snapshot.sh",
        "publish_hold.py",
        "publish_remove_excluded.py",
        "publish_exclusions.py",
        "publish_sync.py",
        "check_export.py",
    ):
        shutil.copy2(_SCRIPT.parent / name, repo / "scripts" / name)
    (repo / "scripts" / "purge_github_actions_runs.py").write_text("print('no purge in a test')\n")
    for name, text in {"curl": "#!/bin/sh\nprintf 200\n", "uvx": _RRT}.items():
        (programs / name).write_text(text)
        (programs / name).chmod(0o755)
    approved = {
        f"scripts/{path.name}": ce.digest(path.read_bytes())
        for path in (repo / "scripts").iterdir()
    }
    approved["README.md"] = ce.digest(files.get("README.md", "x\n").encode())
    private = {
        ce.SETTINGS_FILE: _SETTINGS,
        ce.LIST_FILE: ce.write_list(ce.FileList(approved, frozenset(), None)),
        "vibe-sessions/a.txt": "private\n",  # publish-excluded-ok: made in a scratch repository
    }
    for name, text in {"README.md": "x\n", **private, **files}.items():
        (repo / name).parent.mkdir(exist_ok=True)
        (repo / name).write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=A", "-c", "user.email=a@example.org", "commit", "-q", "-m", "x")
    for name, text in (later or {}).items():
        (repo / name).write_text(text)
    if staged:
        _git(repo, "add", "-A")
    result = subprocess.run(
        ["bash", "scripts/publish_snapshot.sh"],
        cwd=repo,
        env={
            **os.environ,
            "PATH": f"{programs}:{os.environ['PATH']}",
            "GITHUB_TOKEN": "none",
            "CI_REPOSITORY_URL": str(mirror),
            "CI_COMMIT_SHA": _git(repo, "rev-parse", "HEAD"),
            "MIRROR": str(mirror),
            "GIT_ALLOW_PROTOCOL": "file",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    return result, mirror


def test_the_reset_sends_a_clean_export(tmp_path: Path) -> None:
    result, mirror = _reset(tmp_path, {})
    assert result.returncode == 0, result.stdout + result.stderr
    sent = _git(mirror, "ls-tree", "-r", "--name-only", "main").splitlines()
    assert "README.md" in sent
    assert {name.split("/")[0] for name in sent} == {"README.md", "scripts"}


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("name", ["README.md", "scripts/check_export.py"])
def test_the_reset_sends_no_change_that_is_not_committed(
    tmp_path: Path,
    name: str,
    staged: bool,
) -> None:
    text = "" if name == "README.md" else (_SCRIPT.parent / "check_export.py").read_text()
    result, mirror = _reset(tmp_path, {}, {name: text + "# later\n"}, staged)
    assert result.returncode != 0
    assert "not the state of the commit" in result.stdout + result.stderr
    assert _git(mirror, "for-each-ref") == ""


@pytest.mark.parametrize(
    ("files", "reported"),
    [
        ({"README.md": "x\nran on bigbox\n"}, "host: README.md:2"),
        ({"docs/run.log": "x\n"}, "log: docs/run.log"),
        ({"docs/b.md": "x\n"}, "unlisted: docs/b.md"),
        ({ce.SETTINGS_FILE: ""}, "patterns.host is missing"),
    ],
)
def test_the_reset_sends_nothing_when_the_export_is_refused(
    tmp_path: Path,
    files: dict[str, str],
    reported: str,
) -> None:
    result, mirror = _reset(tmp_path, files)
    assert result.returncode != 0
    assert reported in result.stdout + result.stderr
    assert "bigbox" not in result.stdout + result.stderr
    assert _git(mirror, "for-each-ref") == ""
