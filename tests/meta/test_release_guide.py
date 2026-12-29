"""The commands of the release guide, run as they stand there against two local repositories.

``docs/contributor-guide/releasing.md`` tells a maintainer to tag on GitLab first and then the matching
commit on GitHub. Both servers are bare repositories in a temporary directory here: git replaces the
two addresses of GitHub by a path, so a push that went anywhere else would fail.
"""

from __future__ import annotations

import os
import re
import subprocess
from itertools import pairwise
from pathlib import Path

import pytest
import yaml

from tests.meta import test_develop_pytest_junit as rules

ROOT = Path(__file__).resolve().parents[2]
GUIDE = (ROOT / "docs/contributor-guide/releasing.md").read_text(encoding="utf-8")
TAG = "v0.2.0a1"
GITHUB = (
    "https://github.com/Anselmoo/SpectraFit-Core.git",
    "git@github.com:Anselmoo/SpectraFit-Core.git",
)


def _tag_blocks() -> list[str]:
    section = GUIDE.split("\n## Step 4", 1)[1].split("\n## Step 5", 1)[0]
    return re.findall(r"```bash\n(.*?)```", section, flags=re.DOTALL)


def _run(cwd: Path, script: str) -> subprocess.CompletedProcess[str]:
    """Run bash with a git that knows no user, no settings and no server."""
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(cwd.parent),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_ALLOW_PROTOCOL": "file",
    }
    return subprocess.run(
        ["bash", "-eo", "pipefail", "-c", script],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _git(cwd: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True)
    return done.stdout.strip()


@pytest.fixture
def clone(tmp_path: Path) -> Path:
    """A clone whose ``main`` has the first alpha, and the two servers next to it."""
    work = tmp_path / "work"
    work.mkdir()
    for server in ("gitlab.git", "github.git"):
        _git(tmp_path, "init", "-q", "--bare", "-b", "main", server)
    _git(work, "init", "-q", "-b", "main")
    for name, value in {
        "user.name": "t",
        "user.email": "t@example.invalid",
        "commit.gpgsign": "false",
        "tag.gpgsign": "false",
    }.items():
        _git(work, "config", name, value)
    for address in GITHUB:
        _git(work, "config", "--add", f"url.{tmp_path / 'github.git'}.insteadOf", address)
    _git(work, "remote", "add", "gitlab", str(tmp_path / "gitlab.git"))
    (work / "pyproject.toml").write_text('[project]\nversion = "0.2.0-alpha.1"\n')
    (work / "Cargo.toml").write_text('[workspace.package]\nversion = "0.2.0-alpha.1"\n')
    _git(work, "add", ".")
    _git(work, "commit", "-q", "-m", "release")
    _git(work, "push", "-q", "gitlab", "main")
    (work / "scripts").symlink_to(ROOT / "scripts")
    return work


def _sync(clone: Path) -> str:
    """Put the state of ``gitlab/main`` on GitHub as the sync does, and return the commit."""
    source = _git(clone, "rev-parse", "gitlab/main")
    message = f"sync\n\nGitLab-Commit: {source}"
    bot = "committer.email=334580965+spectrafit-core-sync[bot]@users.noreply.github.com"
    sha = _git(clone, "-c", bot, "commit-tree", "gitlab/main^{tree}", "-m", message)
    _git(clone, "push", "-q", str(clone.parent / "github.git"), f"{sha}:refs/heads/main")
    return sha


def test_the_guide_tags_both_sides_at_the_same_state(clone: Path) -> None:
    synced, gitlab, find, github = _tag_blocks()
    sha = _sync(clone)
    for block in (synced, gitlab):
        done = _run(clone, block)
        assert done.returncode == 0, done.stderr
    source = _git(clone, "rev-parse", "gitlab/main")
    assert _git(clone.parent / "gitlab.git", "rev-parse", f"{TAG}^{{commit}}") == source
    assert _git(clone.parent / "github.git", "tag", "--list") == ""

    names = gitlab.split("\n\n", 1)[0]
    done = _run(clone, f"{names}\n{find}\n{github}")
    assert done.returncode == 0, done.stderr
    assert _git(clone.parent / "github.git", "rev-parse", f"{TAG}^{{commit}}") == sha
    tagger = _git(clone.parent / "github.git", "tag", "--list", "--format=%(taggername)", TAG)
    assert tagger == "spectrafit-core-sync[bot]"
    assert _git(clone, "tag", "--list") == TAG


def test_the_first_tag_waits_for_the_sync(clone: Path) -> None:
    """A tag that is set before can stay on a commit that never gets to GitHub."""
    synced, gitlab, *_ = _tag_blocks()
    _sync(clone)
    _git(clone, "commit", "-q", "--allow-empty", "-m", "merged on GitLab, not synced")
    _git(clone, "push", "-q", "gitlab", "HEAD:main")
    assert _run(clone, f"{synced}\n{gitlab}").returncode != 0
    assert _git(clone.parent / "gitlab.git", "tag", "--list") == ""
    assert "fetch gitlab" not in gitlab, "the tag is for the commit that was looked up"


@pytest.mark.parametrize("state", ["no sync", "hold"])
def test_the_second_tag_is_not_reached(clone: Path, state: str) -> None:
    _, gitlab, find, github = _tag_blocks()
    assert _run(clone, gitlab).returncode == 0
    _sync(clone)
    if state == "hold":
        hold = clone / "PUBLISH_HOLD.md"  # publish-excluded-ok: made-up file in tmp_path
        hold.write_text("not yet\n")
    else:
        _git(clone, "commit", "-q", "--allow-empty", "-m", "other")
        _git(clone, "tag", "-f", "-a", "-m", "x", TAG)
    names = gitlab.split("\n\n", 1)[0]
    assert _run(clone, f"{names}\n{find}\n{github}").returncode != 0
    assert _git(clone.parent / "github.git", "tag", "--list") == ""


def test_a_tag_with_another_version_is_not_set(clone: Path) -> None:
    gitlab = _tag_blocks()[1].replace(TAG, "v0.2.0a2")
    assert _run(clone, gitlab).returncode != 0
    assert _git(clone.parent / "gitlab.git", "tag", "--list") == ""


def test_the_mirror_job_is_where_the_guide_says() -> None:
    """The guide sends the maintainer to a pipeline of ``develop``; ``main`` does not have the job."""
    assert "`testpypi:mirror`** is started by hand in a pipeline of `develop`" in GUIDE
    job = rules._jobs()["testpypi:mirror"]
    needed = {name for name in job["variables"] if name.startswith("MIRROR_")}
    assert needed == {"MIRROR_VERSION", "MIRROR_SHA256"}
    assert all(f"`{name}`" in GUIDE for name in needed), "the job stops without them"
    assert rules.job_when(job, "develop push") == "manual"
    assert rules.job_when(job, "main push") is None


def test_the_job_graph_names_the_jobs_of_the_workflow() -> None:
    workflow = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8"))
    graph = GUIDE.split("\n## Job graph", 1)[1]
    described = set(re.findall(r"`([a-z-]+)`", graph)) & set(workflow["jobs"])
    assert described == set(workflow["jobs"])
    chain = re.split(r"\s*->\s*", graph.split("```text\n", 1)[1].split("\n```", 1)[0])
    for before, after in pairwise(chain):
        needs, todo = set(), [after]
        while todo:
            found = workflow["jobs"][todo.pop()].get("needs", [])
            new = {found} if isinstance(found, str) else set(found)
            todo += new - needs
            needs |= new
        assert before in needs
