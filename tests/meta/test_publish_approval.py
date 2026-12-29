"""Tests of scripts/publish_approval.py, all in throwaway repositories.

None of them approves anything in the real list.
"""

from __future__ import annotations

import os
import pty
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import check_export as ce
import publish_approval as pa

SETTINGS = """
identity = "bot <bot@users.example>"
[patterns]
host = ['bigbox']
reference = ['CASE-[0-9]']
repository = ['hidden-project']
program = ['SpectroPro']
"""


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=A", "-c", "user.email=a@example.org", *args],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _commit(root: Path, files: dict[str, str]) -> str:
    for name, text in files.items():
        (root / name).parent.mkdir(exist_ok=True)
        (root / name).write_text(text)
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "x")
    return _git(root, "rev-parse", "HEAD")


def _list(root: Path) -> ce.FileList:
    return ce.load_list((root / ce.LIST_FILE).read_text())


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repository with two files to publish, a private one, and nothing approved."""
    _git(tmp_path, "init", "-q", "-b", "main")
    files = {"README.md": "one\n", "docs/a.md": "one\n", "analysis/a.md": "private\n"}
    empty = ce.write_list(ce.FileList({}, frozenset(), None))
    _commit(tmp_path, {**files, ce.SETTINGS_FILE: SETTINGS, ce.LIST_FILE: empty})
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CI", raising=False)
    return tmp_path


@pytest.fixture
def owner(monkeypatch: pytest.MonkeyPatch) -> mock.Mock:
    """A person at a terminal who types ``approve``."""
    monkeypatch.setattr(pa, "_at_a_terminal", lambda: True)
    answer = mock.Mock(return_value="approve")
    monkeypatch.setattr("builtins.input", answer)
    return answer


def test_an_approval_takes_the_content_from_the_commit(repo: Path, owner: mock.Mock) -> None:
    head = _git(repo, "rev-parse", "HEAD")
    (repo / "README.md").write_text("not committed\n")
    assert pa.main(["approve", head]) == 0
    owner.assert_called_once()
    one = ce.digest(b"one\n")
    assert _list(repo) == ({"README.md": one, "docs/a.md": one}, set(), head)


def test_an_approval_is_for_exactly_the_named_state(repo: Path, owner: mock.Mock) -> None:
    """A file that came later waits, also when an earlier approval had it."""
    first = _git(repo, "rev-parse", "HEAD")
    second = _commit(repo, {"docs/b.md": "two\n", "README.md": "two\n"})
    assert pa.main(["approve", second]) == 0
    assert "docs/b.md" in _list(repo).approved
    assert pa.main(["approve", first]) == 0
    listed = _list(repo)
    assert (listed.approved["README.md"], listed.new) == (ce.digest(b"one\n"), {"docs/b.md"})


@pytest.mark.parametrize("answer", ["", "y", "yes", "Approve"])
def test_another_answer_approves_nothing(repo: Path, owner: mock.Mock, answer: str) -> None:
    owner.return_value = answer
    assert pa.main(["approve", _git(repo, "rev-parse", "HEAD")]) == 2
    assert _list(repo).approved == {}


@pytest.mark.parametrize(
    ("without", "approved"),
    [(None, True), ("stdin", False), ("stdout", False), ("person", False)],
)
def test_an_approval_needs_a_person_at_a_terminal(
    repo: Path,
    without: str | None,
    approved: bool,
) -> None:
    """The real command at a terminal of its own, or with one part of that missing."""
    ours, terminal = pty.openpty()
    os.write(ours, b"approve\n")
    streams = {"stdin": terminal, "stdout": terminal}
    if without in streams:
        streams[without] = subprocess.DEVNULL
    done = subprocess.run(
        [sys.executable, pa.__file__, "approve", _git(repo, "rev-parse", "HEAD")],
        cwd=repo,
        **streams,
        stderr=subprocess.PIPE,
        env={**os.environ, **({"CI": "true"} if without == "person" else {})},
        check=False,
    )
    os.close(terminal)
    os.close(ours)
    assert (done.returncode, bool(_list(repo).approved)) == ((0, True) if approved else (2, False))
    assert (b"only the owner" in done.stderr) is not approved


@pytest.mark.parametrize("name", ["HEAD", "main", "short", "tree", "0" * 40])
def test_an_approval_needs_the_full_number_of_a_commit(
    repo: Path,
    owner: mock.Mock,
    name: str,
) -> None:
    """A name such as HEAD can mean another commit than the one that was looked at."""
    names = {"short": "HEAD~0", "tree": "HEAD^{tree}"}
    given = _git(repo, "rev-parse", names[name]) if name in names else name
    assert pa.main(["approve", given[:12] if name == "short" else given]) == 2
    owner.assert_not_called()
    assert _list(repo).approved == {}


def test_the_review_names_what_is_new_or_changed(
    repo: Path,
    owner: mock.Mock,
    capsys: pytest.CaptureFixture[str],
) -> None:
    first = _git(repo, "rev-parse", "HEAD")
    assert pa.main(["review"]) == 1
    assert capsys.readouterr().out.splitlines()[:2] == ["  new: README.md", "  new: docs/a.md"]
    pa.main(["approve", first])
    _git(repo, "commit", "-q", "-a", "-m", "the approval")
    capsys.readouterr()
    assert pa.main(["review"]) == 0
    second = _commit(repo, {"docs/a.md": "two\n", "docs/b.md": "two\n", "analysis/b.md": "x\n"})
    (repo / "README.md").write_text("not committed\n")
    capsys.readouterr()
    assert pa.main(["review"]) == 1
    out = capsys.readouterr().out
    assert out.splitlines()[:2] == ["  changed: docs/a.md", "  new: docs/b.md"]
    assert f"publish_approval.py approve {second}" in out
    assert _list(repo).commit == first


def test_the_review_shows_the_difference_to_what_was_approved(
    repo: Path,
    owner: mock.Mock,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """A new file is shown in full, also when the approved commit had it as a private one."""
    _commit(repo, {"docs/a.md": "same\none\n"})
    pa.main(["approve", _git(repo, "rev-parse", "HEAD")])
    listed = _list(repo)
    fewer = {"docs/a.md": listed.approved["docs/a.md"]}
    _commit(repo, {ce.LIST_FILE: ce.write_list(listed._replace(approved=fewer))})
    _commit(repo, {"docs/a.md": "same\ntwo\n"})
    capfd.readouterr()
    assert pa.main(["review", "--diff"]) == 1
    lines = capfd.readouterr().out.splitlines()
    assert {"-one", "+two", " same", "+one"} <= set(lines)
    assert pa.main(["review", "--diff", "--under", "README"]) == 1
    out = capfd.readouterr().out
    assert "+one" in out
    assert "docs/a.md" not in out


def test_a_file_is_shown_in_full_when_the_approved_content_is_not_at_hand(
    repo: Path,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """The list names a commit, but another content: the difference to it would mislead."""
    head = _git(repo, "rev-parse", "HEAD")
    other = {"README.md": ce.digest(b"other\n"), "docs/a.md": ce.digest(b"one\n")}
    for commit in (head, "0a" * 20, None):
        text = ce.write_list(ce.FileList(other, frozenset(), commit))
        (repo / ce.LIST_FILE).write_text(text)
        capfd.readouterr()
        assert pa.main(["review", "--diff"]) == 1
        out = capfd.readouterr().out
        assert "  changed: README.md\n" in out
        assert "+one" in out


def test_git_settings_cannot_hide_a_difference(
    repo: Path,
    capfd: pytest.CaptureFixture[str],
) -> None:
    (repo / ".git" / "info").mkdir(exist_ok=True)
    (repo / ".git" / "info" / "attributes").write_text("*.md diff=quiet\n")
    _git(repo, "config", "diff.quiet.textconv", "true")
    _git(repo, "config", "diff.external", "true")
    assert pa.main(["review", "--diff"]) == 1
    assert capfd.readouterr().out.count("+one") == 2


def test_the_review_shows_a_name_as_the_check_does(
    repo: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _commit(repo, {"docs/hidden-project.md": "x\n"})
    pa.main(["review"])
    assert "  new: docs/***.md\n" in capsys.readouterr().out


def test_the_exceptions_are_printed_as_they_have_to_be(
    repo: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    old = '[[allow]]\nkind = "program"\nreason = "r"\n[allow.files]\n"docs/a.md" = '
    first = '{ count = 1, sha256 = "' + "0a" * 32 + '" }'
    _commit(repo, {"docs/a.md": "SpectroPro\n", ce.SETTINGS_FILE: SETTINGS + old + first})
    assert pa.main(["exceptions"]) == 1
    line = capsys.readouterr().out.splitlines()[1]
    assert line.startswith('"docs/a.md" = {')
    _commit(repo, {ce.SETTINGS_FILE: SETTINGS + old + line.partition(" = ")[2]})
    assert pa.main(["exceptions"]) == 0
    _git(repo, "rm", "-q", "docs/a.md")
    _git(repo, "commit", "-q", "-m", "gone")
    capsys.readouterr()
    assert pa.main(["exceptions"]) == 0
    assert "0 of 1 exceptions do not hold; 1 not looked at" in capsys.readouterr().out


def test_no_job_no_hook_and_no_task_approves() -> None:
    """The command is for the owner's hand. These three scripts name it in their texts."""
    places = [
        ROOT / name for name in (".gitlab-ci.yml", ".pre-commit-config.yaml", "pyproject.toml")
    ]
    for folder in (".gitlab", ".github", ".claude/hooks", "scripts"):
        places += [path for path in (ROOT / folder).rglob("*") if path.is_file()]
    named = {
        path.relative_to(ROOT).as_posix()
        for path in places
        if b"publish_approval" in path.read_bytes() and path.suffix != ".pyc"
    }
    assert named == {
        f"scripts/{n}.py" for n in ("check_export", "publish_approval", "publish_exclusions")
    }
