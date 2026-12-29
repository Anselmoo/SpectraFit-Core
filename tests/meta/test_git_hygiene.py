"""The sweep at the start of an agent session removes no worktree with work in it."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / ".claude/hooks/tests/test_git_hygiene.sh"


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_the_cases_of_the_sweep_pass() -> None:
    run = subprocess.run(["bash", str(SCRIPT)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "(keep) new branch, unsaved file: still there" in run.stdout
