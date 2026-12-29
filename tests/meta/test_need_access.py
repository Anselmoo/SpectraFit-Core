"""Tests of scripts/need_access.py: a task that needs the maintainers' access says so and stops.

The tasks run through poe in a throwaway repository, which has neither the remotes nor the host.
``ssh`` is a stand-in, so nothing here opens a connection.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "need_access.py"
MIRROR_TASKS = ("backport_github", "check_stale_github_branches")


def _server_tasks() -> list[str]:
    """The tasks that run something on the benchmark host."""
    tasks = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["poe"]["tasks"]
    return [name for name, task in tasks.items() if "remote_bench.sh" in str(task)]


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


@pytest.fixture
def outside(tmp_path: Path) -> Path:
    """A checkout as an outside reader has it."""
    root = tmp_path / "outside"
    (root / "scripts").mkdir(parents=True)
    _git(root, "init", "-q", "-b", "main")
    for name in (
        "pyproject.toml",
        "scripts/need_access.py",
        "scripts/remote_bench.sh",
        "scripts/backport_from_github.py",
        "scripts/check_stale_github_branches.py",
    ):
        shutil.copy2(ROOT / name, root / name)
    return root


def _run(root: Path, *command: str, ssh: int = 255, **env: str) -> subprocess.CompletedProcess[str]:
    """Run a command with an ``ssh`` that ends with the code ``ssh`` and says what a real one says."""
    programs = root.parent / "bin"
    programs.mkdir(exist_ok=True)
    (programs / "ssh").write_text(f"#!/bin/sh\necho 'ssh: no such host' >&2\nexit {ssh}\n")
    (programs / "ssh").chmod(0o755)
    clean = {k: v for k, v in os.environ.items() if k != "REMOTE" and not k.startswith("POE_")}
    return subprocess.run(
        command,
        cwd=root,
        env={**clean, "PATH": f"{programs}:{clean['PATH']}", **env},
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


@pytest.mark.parametrize("env", [{}, {"REMOTE": "nowhere.invalid"}])
@pytest.mark.parametrize("task", [*_server_tasks(), *MIRROR_TASKS])
def test_a_task_ends_outside_with_one_sentence(
    outside: Path,
    task: str,
    env: dict[str, str],
) -> None:
    pytest.importorskip("poethepoet")
    result = _run(outside, sys.executable, "-m", "poethepoet", "-q", task, **env)
    assert result.returncode != 0
    assert result.stdout == ""
    (sentence,) = [line for line in result.stderr.splitlines() if line.strip()]
    assert sentence.startswith("This task is for maintainers: ")
    assert sentence.endswith(".")


def test_every_command_of_the_benchmark_host_has_a_task() -> None:
    assert len(_server_tasks()) == 5


def test_a_server_that_answers_is_enough(outside: Path) -> None:
    command = (sys.executable, str(SCRIPT), "server")
    assert _run(outside, *command, ssh=0, REMOTE="host").returncode == 0
    (outside / ".env").write_text("OTHER=x\nREMOTE='host'\n")
    assert _run(outside, *command, ssh=0).returncode == 0
    (outside / ".env").write_text("REMOTE=\n")
    assert _run(outside, *command, ssh=0).returncode == 1


@pytest.mark.parametrize(
    ("present", "code"),
    [((), 1), (("gitlab",), 1), (("github",), 1), (("gitlab", "github"), 0)],
)
def test_both_repositories_have_to_answer(
    outside: Path,
    present: tuple[str, ...],
    code: int,
) -> None:
    for name in ("gitlab", "github"):
        bare = outside.parent / f"{name}.git"
        if name in present:
            _git(outside, "init", "-q", "--bare", str(bare))
        _git(outside, "remote", "add", name, str(bare))
    result = _run(outside, sys.executable, str(SCRIPT), "repositories")
    assert result.returncode == code
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize(
    ("command", "passed_on"),
    [
        (("backport_github",), ["--github-branch", "main"]),
        (("backport_github", "a b", "--squash"), ["--github-branch", "a b", "--squash"]),
        (("backport_github", "x", "--open-mr"), ["--github-branch", "x", "--open-mr"]),
        (("check_stale_github_branches",), ["--min-age-days", "14"]),
        (
            ("check_stale_github_branches", "--min-age-days", "3", "--strict"),
            ["--min-age-days", "3", "--strict"],
        ),
    ],
)
def test_a_task_with_access_gets_its_arguments(
    outside: Path,
    command: tuple[str, ...],
    passed_on: list[str],
) -> None:
    pytest.importorskip("poethepoet")
    (outside / "scripts" / "need_access.py").write_text("")
    for name in ("backport_from_github.py", "check_stale_github_branches.py"):
        (outside / "scripts" / name).write_text("import sys\nprint(sys.argv[1:])\n")
    result = _run(outside, sys.executable, "-m", "poethepoet", "-q", *command)
    assert (result.returncode, result.stdout.strip()) == (0, str(passed_on))
