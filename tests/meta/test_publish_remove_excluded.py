"""Tests for scripts/publish_remove_excluded.py.

Runs the script as a subprocess against a scratch git repo, mirroring the
tests/meta/test_self_heal_automation.py convention."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest


def _run_remove_excluded(repo: Path) -> subprocess.CompletedProcess[str]:
    script = Path(__file__).resolve().parents[2] / "scripts" / "publish_remove_excluded.py"
    return subprocess.run(
        [sys.executable, str(script)],
        cwd=repo,
        text=True,
        capture_output=True,
        check=False,
    )


def _init_repo(repo: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.invalid"],
        cwd=repo,
        check=True,
    )
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)


def test_removes_excluded_paths_and_leaves_others(tmp_path: Path) -> None:
    _init_repo(tmp_path)

    (tmp_path / "docs" / "superpowers" / "plans").mkdir(parents=True)
    (tmp_path / "docs" / "superpowers" / "plans" / "x.md").write_text("plan")
    (tmp_path / ".claude" / "audit").mkdir(parents=True)
    (tmp_path / ".claude" / "audit" / "run.jsonl").write_text("{}")
    (tmp_path / "analysis" / "crates").mkdir(parents=True)
    (tmp_path / "analysis" / "crates" / "PREFLIGHT.md").write_text("preflight")
    (tmp_path / ".github" / "workflows").mkdir(parents=True)
    (tmp_path / ".github" / "workflows" / "ci.yml").write_text("name: ci\n")

    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "seed"], cwd=tmp_path, check=True)

    result = _run_remove_excluded(tmp_path)

    assert result.returncode == 0, result.stderr
    tracked = subprocess.run(
        ["git", "ls-files"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    assert "docs/superpowers/plans/x.md" not in tracked
    assert ".claude/audit/run.jsonl" not in tracked
    assert ".github/workflows/ci.yml" in tracked
    assert (tmp_path / ".github" / "workflows" / "ci.yml").exists()

    # Every non-published path is simply removed, including nested ones under a
    # private root such as `analysis/`.
    assert "analysis/crates/PREFLIGHT.md" not in tracked
    assert not (tmp_path / "analysis" / "crates" / "PREFLIGHT.md").exists()


def test_no_excluded_paths_present_is_a_no_op(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    (tmp_path / ".github" / "workflows").mkdir(parents=True)
    (tmp_path / ".github" / "workflows" / "ci.yml").write_text("name: ci\n")
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "seed"], cwd=tmp_path, check=True)

    result = _run_remove_excluded(tmp_path)

    assert result.returncode == 0, result.stderr
    assert "nothing to remove" in result.stdout
    tracked = subprocess.run(
        ["git", "ls-files"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    assert tracked == [".github/workflows/ci.yml"]


def test_removes_excluded_paths_with_no_head_commit_yet(tmp_path: Path) -> None:
    """Reproduce the orphan-branch/unborn-HEAD state the module docstring names
    as the reason `git rm` needs `-f`: paths staged in the index but never
    committed, so there is no HEAD for git's "does this match HEAD" safety
    check to compare against. Without `-f`, `git rm` refuses with "the
    following file has changes staged in the index" and exits non-zero —
    empirically confirmed by reproducing this exact state in a scratch repo
    before writing this test."""
    _init_repo(tmp_path)

    (tmp_path / ".claude" / "audit").mkdir(parents=True)
    (tmp_path / ".claude" / "audit" / "run.jsonl").write_text("{}")
    (tmp_path / ".github" / "workflows").mkdir(parents=True)
    (tmp_path / ".github" / "workflows" / "ci.yml").write_text("name: ci\n")

    # Staged, but deliberately never committed — no HEAD commit exists yet,
    # mirroring rrt's `git checkout --orphan` branch state.
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True)

    result = _run_remove_excluded(tmp_path)

    assert result.returncode == 0, result.stderr
    tracked = subprocess.run(
        ["git", "ls-files"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    assert ".claude/audit/run.jsonl" not in tracked
    assert ".github/workflows/ci.yml" in tracked


def _tracked(repo: Path) -> list[str]:
    """Every path in the index of `repo`, unquoted."""
    out = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=repo,
        capture_output=True,
        check=True,
    ).stdout
    return [os.fsdecode(name) for name in out.split(b"\0") if name]


@pytest.mark.skipif(sys.platform != "linux", reason="other systems refuse some of these names")
@pytest.mark.parametrize(
    "name",
    ["gr\u00f6\u00dfe.md", 'a "quoted" name.md', "a\ttab.md"],
    ids=["non-ascii", "quote", "tab"],
)
def test_removes_private_names_git_would_quote(tmp_path: Path, name: str) -> None:
    """A private path git prints quoted is removed; a public one of that name stays."""
    _init_repo(tmp_path)
    for folder in ("analysis", "docs"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / name).write_text(folder)
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True)

    result = _run_remove_excluded(tmp_path)

    assert result.returncode == 0, result.stderr
    assert _tracked(tmp_path) == [f"docs/{name}"]
    assert not (tmp_path / "analysis" / name).exists()


@pytest.mark.skipif(sys.platform == "win32", reason="Windows forbids these file names")
def test_a_private_name_is_never_read_as_a_pattern(tmp_path: Path) -> None:
    """A private file called ``*.md`` takes no published file with it."""
    _init_repo(tmp_path)
    for name in ("*.md", ":(top)README.md", "README.md"):
        (tmp_path / name).write_text("x")
    subprocess.run(["git", "--literal-pathspecs", "add", "-A"], cwd=tmp_path, check=True)

    result = _run_remove_excluded(tmp_path)

    assert result.returncode == 0, result.stderr
    assert _tracked(tmp_path) == ["README.md"]


def test_refuses_when_an_excluded_path_is_left(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The index is read again after the removal; a private path left in it is an error."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import publish_remove_excluded as script  # ty: ignore[unresolved-import]

    _init_repo(tmp_path)
    (tmp_path / "analysis").mkdir()
    (tmp_path / "analysis" / "kept.md").write_text("private")
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(script, "remove_paths", lambda _paths: None)

    assert script.main() == 1
    assert "analysis/kept.md" in capsys.readouterr().err
