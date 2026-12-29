"""Tests for scripts/fast_lane_gate.py — the fast-lane publish diff-gate.

Covers: all-`.github/`-diff passes; a non-`.github/` path fails with a
message pointing at publish:github; a broken YAML file fails with a clear
message; the known exclude-list paths are correctly ignored; the exception for an urgent
repair takes the full SHA of the head commit and nothing else.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest


def _run_gate(
    repo: Path,
    *args: str,
    hotfix: str | None = None,
) -> subprocess.CompletedProcess[str]:
    env = {name: value for name, value in os.environ.items() if name != "HOTFIX_COMMIT"}
    if hotfix is not None:
        env["HOTFIX_COMMIT"] = hotfix
    script = Path(__file__).resolve().parents[2] / "scripts" / "fast_lane_gate.py"
    return subprocess.run(
        [sys.executable, str(script), *args],
        cwd=repo,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def _init_repo_with_commit(repo: Path, files: dict[str, str]) -> str:
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.invalid"],
        cwd=repo,
        check=True,
    )
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    for rel_path, content in files.items():
        path = repo / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=repo, check=True)
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _commit_changes(
    repo: Path,
    files: dict[str, str],
    removed: list[str] | None = None,
) -> None:
    for rel_path, content in files.items():
        path = repo / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    for rel_path in removed or []:
        (repo / rel_path).unlink()
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "head"], cwd=repo, check=True)


def test_all_github_workflow_diff_passes(tmp_path: Path) -> None:
    base_sha = _init_repo_with_commit(
        tmp_path,
        {".github/workflows/ci.yml": "name: ci\non: push\n"},
    )
    _commit_changes(
        tmp_path,
        {".github/workflows/ci.yml": "name: ci\non: [push, pull_request]\n"},
    )
    result = _run_gate(tmp_path, base_sha, "HEAD")
    assert result.returncode == 0, result.stdout + result.stderr


def test_non_github_path_fails_with_pointer_to_full_pipeline(tmp_path: Path) -> None:
    base_sha = _init_repo_with_commit(tmp_path, {"README.md": "hello\n"})
    _commit_changes(
        tmp_path,
        {
            ".github/workflows/ci.yml": "name: ci\n",
            "python/spectrafit_core/fit.py": "# changed\n",
        },
    )
    result = _run_gate(tmp_path, base_sha, "HEAD")
    assert result.returncode == 1
    assert "python/spectrafit_core/fit.py" in result.stdout + result.stderr
    assert "publish:github" in result.stdout + result.stderr


def test_broken_yaml_file_fails_with_clear_message(tmp_path: Path) -> None:
    base_sha = _init_repo_with_commit(
        tmp_path,
        {".github/workflows/ci.yml": "name: ci\n"},
    )
    _commit_changes(
        tmp_path,
        {".github/workflows/ci.yml": "name: ci\n  bad indent: [unclosed\n"},
    )
    result = _run_gate(tmp_path, base_sha, "HEAD")
    assert result.returncode == 1
    combined = result.stdout + result.stderr
    assert ".github/workflows/ci.yml" in combined
    assert "yaml" in combined.lower() or "parse" in combined.lower()


def test_known_excluded_paths_are_ignored(tmp_path: Path) -> None:
    base_sha = _init_repo_with_commit(tmp_path, {"analysis/crates/PREFLIGHT.md": "old\n"})
    _commit_changes(
        tmp_path,
        {
            "analysis/crates/PREFLIGHT.md": "new preflight\n",
            "docs/superpowers/plans/2026-07-11-x.md": "plan\n",
            "docs/superpowers/specs/2026-07-11-y.md": "spec\n",
            "docs/superpowers/ledgers/2026-07-11-z.md": "ledger\n",
            ".claude/audit/run.jsonl": "{}\n",
            ".github/workflows/ci.yml": "name: ci\n",
        },
    )
    result = _run_gate(tmp_path, base_sha, "HEAD")
    assert result.returncode == 0, result.stdout + result.stderr


def test_head_ref_defaults_to_head(tmp_path: Path) -> None:
    base_sha = _init_repo_with_commit(
        tmp_path,
        {".github/workflows/ci.yml": "name: ci\n"},
    )
    _commit_changes(tmp_path, {".github/workflows/ci.yml": "name: ci\non: push\n"})
    result = _run_gate(tmp_path, base_sha)
    assert result.returncode == 0, result.stdout + result.stderr


def test_bad_base_ref_fails_with_clear_message(tmp_path: Path) -> None:
    _init_repo_with_commit(tmp_path, {".github/workflows/ci.yml": "name: ci\n"})
    _commit_changes(tmp_path, {".github/workflows/ci.yml": "name: ci\non: push\n"})
    result = _run_gate(tmp_path, "nonexistent_ref", "HEAD")
    assert result.returncode == 1
    combined = result.stdout + result.stderr
    # Should print a clear message, not a Python traceback.
    assert "fast_lane_gate: FAILED" in combined
    assert "Could not diff" in combined or "nonexistent_ref" in combined
    assert "publish:github" in combined
    assert "Traceback" not in combined
    assert "CalledProcessError" not in combined


@pytest.mark.skipif(sys.platform != "linux", reason="other systems refuse some of these names")
@pytest.mark.parametrize(
    "name",
    ["gr\u00f6\u00dfe.md", 'a "quoted" name.md', "a\ttab.md"],
    ids=["non-ascii", "quote", "tab"],
)
def test_a_published_name_git_would_quote_is_not_dropped(tmp_path: Path, name: str) -> None:
    """Read quoted, the path would match no include pattern and pass as not published."""
    base_sha = _init_repo_with_commit(tmp_path, {"README.md": "hello\n"})
    _commit_changes(tmp_path, {f"docs/{name}": "new\n"})

    result = _run_gate(tmp_path, base_sha, "HEAD")

    assert result.returncode == 1, result.stdout + result.stderr
    assert "non-.github/ path(s) changed" in result.stdout


def test_a_published_file_moved_to_a_private_folder_is_not_dropped(tmp_path: Path) -> None:
    """As a rename git names the new path only, which is private: the removal would pass unseen."""
    base_sha = _init_repo_with_commit(tmp_path, {"docs/a.md": "one\ntwo\nthree\n"})
    _commit_changes(tmp_path, {"analysis/a.md": "one\ntwo\nthree\n"}, removed=["docs/a.md"])

    result = _run_gate(tmp_path, base_sha, "HEAD")

    assert result.returncode == 1, result.stdout + result.stderr
    assert "docs/a.md" in result.stdout


@pytest.mark.skipif(sys.platform != "linux", reason="other systems refuse such a name")
def test_a_name_that_is_not_utf8_is_reported_without_a_traceback(tmp_path: Path) -> None:
    base_sha = _init_repo_with_commit(tmp_path, {"README.md": "hello\n"})
    _commit_changes(tmp_path, {"docs/\udcff.md": "new\n"})

    result = _run_gate(tmp_path, base_sha, "HEAD")

    assert result.returncode == 1
    assert "Traceback" not in result.stderr
    assert "docs/\\udcff.md" in result.stdout
    assert "publish:github" in result.stdout


def _head(repo: Path) -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _repair(repo: Path, workflow: str = "name: ci\n") -> tuple[str, str]:
    """A commit with a workflow and a path outside ``.github/``; the base and the head."""
    base = _init_repo_with_commit(repo, {"README.md": "hello\n"})
    _commit_changes(repo, {".github/workflows/ci.yml": workflow, "docs/a.md": "new\n"})
    return base, _head(repo)


def test_the_full_sha_of_the_head_lets_a_repair_through_and_says_so(tmp_path: Path) -> None:
    base, head = _repair(tmp_path)
    result = _run_gate(tmp_path, base, "HEAD", hotfix=head)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "EXCEPTION" in result.stdout
    assert "1 path(s) outside .github/" in result.stdout
    assert "all under .github/" not in result.stdout


@pytest.mark.parametrize(
    "form",
    ["", "{base}", "{head:.12}", "{head:.39}", "{head}0", " {head}", "{head}\n", "HEAD", "true"],
)
def test_any_other_value_refuses_as_without_the_variable(tmp_path: Path, form: str) -> None:
    base, head = _repair(tmp_path)
    result = _run_gate(tmp_path, base, "HEAD", hotfix=form.format(base=base, head=head))
    plain = _run_gate(tmp_path, base, "HEAD")
    assert result.returncode == plain.returncode == 1
    assert result.stdout == plain.stdout
    assert "docs/a.md" in result.stdout
    assert "EXCEPTION" not in result.stdout


def test_the_sha_in_capitals_refuses(tmp_path: Path) -> None:
    base, head = _repair(tmp_path)
    if head == head.upper():
        pytest.skip("this SHA has digits only")
    assert _run_gate(tmp_path, base, "HEAD", hotfix=head.upper()).returncode == 1


def test_the_exception_ends_with_the_next_commit(tmp_path: Path) -> None:
    base, head = _repair(tmp_path)
    _commit_changes(tmp_path, {"docs/b.md": "later\n"})
    assert _run_gate(tmp_path, base, "HEAD", hotfix=head).returncode == 1


def test_the_exception_keeps_the_yaml_check(tmp_path: Path) -> None:
    base, head = _repair(tmp_path, workflow="name: ci\n  bad indent: [unclosed\n")
    result = _run_gate(tmp_path, base, "HEAD", hotfix=head)
    assert result.returncode == 1
    assert "invalid YAML" in result.stdout


def test_the_exception_leaves_the_yaml_of_gitlab_alone(tmp_path: Path) -> None:
    """``!reference`` is a tag of GitLab; under ``.github/`` the same file still refuses."""
    tagged = "job:\n  rules: !reference [.rules, rules]\n"
    base = _init_repo_with_commit(tmp_path, {"README.md": "hello\n"})
    _commit_changes(tmp_path, {".gitlab/30-test.yml": tagged, ".gitlab-ci.yml": tagged})
    result = _run_gate(tmp_path, base, "HEAD", hotfix=_head(tmp_path))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 path(s) outside .github/" in result.stdout

    _commit_changes(tmp_path, {".github/workflows/ci.yml": tagged})
    result = _run_gate(tmp_path, base, "HEAD", hotfix=_head(tmp_path))
    assert result.returncode == 1
    assert "invalid YAML" in result.stdout
    assert ".github/workflows/ci.yml:" in result.stdout
    assert ".gitlab" not in result.stdout


def test_the_variable_changes_nothing_when_all_is_under_github(tmp_path: Path) -> None:
    base = _init_repo_with_commit(tmp_path, {".github/workflows/ci.yml": "name: ci\n"})
    _commit_changes(tmp_path, {".github/workflows/ci.yml": "name: ci\non: push\n"})
    plain = _run_gate(tmp_path, base, "HEAD")
    assert plain.returncode == 0
    assert _run_gate(tmp_path, base, "HEAD", hotfix="0" * 40).stdout == plain.stdout
