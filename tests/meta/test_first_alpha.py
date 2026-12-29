"""``0.2.0a1`` passes every check of the version, shown on a copy of the version files.

The copy starts from ``0.1.3`` whatever version the repository has, so these tests hold after every
bump as well. It is then bumped by the release tool itself. The version has three spellings: ``0.2.0-alpha.1`` in the
source files, because the release tool and Cargo read semver only; ``0.2.0a1`` in the metadata of the
wheels and in the tag ``v0.2.0a1``; and ``0.2.0a1.dev<time>`` for the development uploads before it.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from packaging.version import Version

from tests.meta import test_citation_metadata_consistency as citation
from tests.meta import test_version_beta as maturity

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import release_check as release  # ty: ignore[unresolved-import]
import stamp_dev_version as stamp  # ty: ignore[unresolved-import]

START = "0.1.3"
SOURCE = "0.2.0-alpha.1"
INDEX = "0.2.0a1"


def _run(repo: Path, *command: str) -> str:
    done = subprocess.run(command, cwd=repo, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout


def _git(repo: Path, *args: str) -> str:
    identity = ("-c", "user.name=t", "-c", "user.email=t@example.invalid")
    return _run(repo, "git", *identity, "-c", "commit.gpgsign=false", *args)


def _targets() -> dict[str, str]:
    """The files that name the version, each with a pattern whose one group is the version."""
    patterns = {
        "pep621": r'^version = "([^"]+)"$',
        "package_json": r'^  "version": "([^"]+)",$',
        None: r'^version = "([^"]+)"$',
    }
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    targets = config["tool"]["rrt"]["version_targets"]
    return {t["path"]: t.get("pattern") or patterns[t.get("kind")] for t in targets}


def _put(path: Path, pattern: str, value: str) -> None:
    """Write ``value`` over the group of the first match of ``pattern``."""
    text = path.read_text(encoding="utf-8")
    match = re.search(pattern, text, re.MULTILINE)
    assert match, f"{path.name} has no {pattern}"
    path.write_text(text[: match.start(1)] + value + text[match.end(1) :], encoding="utf-8")


def _go_back(repo: Path) -> None:
    """Put the copy into the state before the first alpha, whatever was released since."""
    for name, pattern in _targets().items():
        _put(repo / name, pattern, START)
    _put(repo / "pyproject.toml", r'^next_version = "([^"]+)"$', "0.2.0")
    _put(repo / "pyproject.toml", r'^next_prerelease = "([^"]+)"$', INDEX)
    work = r"^## \[Unreleased\]\n((?:.*\n)*?)## \[" + re.escape(START) + r"\]"
    _put(repo / "CHANGELOG.md", work, "\n### Added\n\n- Something new.\n\n")


def _state() -> dict[str, bytes]:
    return {name: (ROOT / name).read_bytes() for name in [*_targets(), "CHANGELOG.md"]}


@pytest.fixture(scope="module")
def before() -> dict[str, bytes]:
    """The version files of the repository, read before anything is bumped."""
    return _state()


@pytest.fixture(scope="module")
def bumped(before: dict[str, bytes], tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A repository of the version files after the bump, merged into ``main`` and tagged."""
    repo = tmp_path_factory.mktemp("alpha") / "repo"
    for name in [*before, ".zenodo.json"]:
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / name, repo / name)
    _go_back(repo)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "before")
    tool = (sys.executable, "-m", "repo_release_tools")
    _run(repo, *tool, "bump", SOURCE, "--no-commit", "--no-update", "--no-pin-sync")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "chore: bump version")
    _git(repo, "branch", "-f", "main")
    _git(repo, "tag", "-a", "-m", "release", f"v{INDEX}")
    return repo


def test_the_release_tool_accepts_it(bumped: Path) -> None:
    out = _run(bumped, sys.executable, "-m", "repo_release_tools", "release", "check")
    assert out.count(SOURCE) == len(_targets())


def test_the_changelog_has_its_section(bumped: Path) -> None:
    text = (bumped / "CHANGELOG.md").read_text(encoding="utf-8")
    first, second = re.findall(r"(?m)^## \[(.+?)\]", text)[:2]
    assert (first, second) == ("Unreleased", SOURCE)


def test_the_version_tests_accept_it(bumped: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(maturity, "_PYPROJECT", bumped / "pyproject.toml")
    assert maturity._project()["version"] == SOURCE
    maturity.test_an_alpha_belongs_to_the_announced_series()
    maturity.test_version_is_semver_parseable()
    maturity.test_classifier_is_beta()


def test_the_citation_files_agree(bumped: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in vars(citation).copy().items():
        if isinstance(value, Path) and value.is_relative_to(ROOT):
            monkeypatch.setattr(citation, name, bumped / value.relative_to(ROOT))
    assert citation._pyproject()["version"] == SOURCE
    citation.test_version_agrees_across_pyproject_citation_codemeta()


def test_the_tag_is_accepted_and_no_other(bumped: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(bumped)
    assert release.main(["tag", f"v{INDEX}", "--main", "main"]) == 0
    for tag in (f"v{SOURCE}", "v0.2.0", "v0.2.0a2"):
        assert release.main(["tag", tag, "--main", "main"]) == 1


def test_the_spellings_are_one_version() -> None:
    assert str(Version(SOURCE)) == release.index_spelling(SOURCE) == INDEX
    assert Version(INDEX).is_prerelease


def test_after_the_tag_the_next_alpha_has_to_be_named(
    bumped: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The upload for the state after the release is refused until the base has moved on."""
    monkeypatch.chdir(bumped)
    tags = _git(bumped, "tag", "--list").split()
    with pytest.raises(stamp.Refusal, match="released already"):
        stamp.require_next(INDEX, tags)
    stamp.require_next("0.2.0a2", tags)


def test_the_stamp_of_a_development_version_replaces_it(bumped: Path, tmp_path: Path) -> None:
    target = tmp_path / "pyproject.toml"
    shutil.copy(bumped / "pyproject.toml", target)
    version = stamp.dev_version("0.2.0a2", 1_798_761_599)
    stamp.require_dev_version(version)
    stamp.rewrite_pyproject(target, version, None)
    assert tomllib.loads(target.read_text(encoding="utf-8"))["project"]["version"] == version
    assert Version(INDEX) < Version(version) < Version("0.2.0a2")


@pytest.mark.usefixtures("bumped")
def test_the_real_tree_is_not_bumped_by_this_test(before: dict[str, bytes]) -> None:
    assert _state() == before
