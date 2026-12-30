"""Tests for scripts/publish_sync.py — the GitLab -> GitHub append-only sync.

Pure-git plumbing (tree building, commit-tree, rev-parse, push) is exercised
against a throwaway local "repo" + a throwaway local bare "remote" — no
network needed, since `git push`/`git fetch` work fine against a local bare
repo path. The GitHub REST layer is exercised with `_api_request` (or the
higher-level API helpers) mocked out — no network call is ever made from
these tests.

The anonymity contract (bot author + committer, fixed message, only the
`GitLab-Commit:` trailer from GitLab) and the fast-forward landing are pinned
end-to-end against a local bare "mirror": see the `main()` tests at the end.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import check_export as ce
import publish_sync as sync  # ty: ignore[unresolved-import]

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "publish_sync.py"


class NetworkError(BaseException):
    """A test tried to reach the network. No handler of the script catches it."""


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep every test of this file off the network, also when the script is broken.

    git may only use local paths, a program that is started finds a proxy that does not exist, and
    a connection from this process raises an error that nothing catches.
    """

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise NetworkError

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(sync.urllib.request, "urlopen", refuse)
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    for name in ("http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
        monkeypatch.setenv(name.upper(), "http://127.0.0.1:9")
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)


def test_the_network_is_blocked(tmp_path: Path) -> None:
    with pytest.raises(NetworkError):
        sync._api_request("https://api.github.com/", "x")
    with pytest.raises(NetworkError):
        socket.create_connection(("127.0.0.1", 9))
    _init_repo(tmp_path / "repo")
    with pytest.raises(subprocess.CalledProcessError) as info:
        _git(tmp_path / "repo", "ls-remote", "https://127.0.0.1:9/x.git")
    assert "transport 'https' not allowed" in info.value.stderr


def _git(
    repo: Path,
    *args: str,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )


def _init_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "Test")


def _write(repo: Path, files: dict[str, str]) -> None:
    for rel_path, content in files.items():
        path = repo / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def _commit(repo: Path, files: dict[str, str], message: str, committer: str = "") -> str:
    """Commit ``files``; the list, if there is one, approves the new content of known paths."""
    _write(repo, files)
    if (repo / ce.LIST_FILE).exists() and ce.LIST_FILE not in files:
        _write(repo, {ce.LIST_FILE: _approving(repo)})
    _git(repo, "add", "-A")
    env = {**os.environ, "GIT_COMMITTER_EMAIL": committer} if committer else None
    _git(repo, "commit", "-q", "-m", message, env=env)
    return _git(repo, "rev-parse", "HEAD").stdout.strip()


def _approving(repo: Path) -> str:
    """The list with the present content of each path of ``_APPROVED``."""
    present = {path: repo / path for path in _APPROVED if (repo / path).exists()}
    approved = {path: ce.digest(file.read_bytes()) for path, file in present.items()}
    return ce.write_list(ce.FileList(approved, frozenset(), None))


_BOT = ("spectrafit-core-sync[bot]", "334580965+spectrafit-core-sync[bot]@users.noreply.github.com")

_SETTINGS = f"""
identity = "{_BOT[0]} <{_BOT[1]}>"
[patterns]
host = ['bigbox']
reference = ['CASE-']
repository = ['hidden-project']
program = ['SpectroPro']
"""
_APPROVED = (
    "README.md",
    ".github/workflows/ci.yml",
    "python/spectrafit_core/fit.py",
    "docs/a.md",
    "docs/contrib.md",
)


def _make_repo_with_remote(tmp_path: Path) -> tuple[Path, Path]:
    """A local "gitlab" checkout plus a local bare "remote" standing in for
    the GitHub mirror, already carrying one published commit."""
    remote = tmp_path / "remote.git"
    # -b main: independent of the caller's init.defaultBranch (git <2.28
    # defaults to "master", and even on newer git a global config can set
    # anything). Without it the bare remote's HEAD may not be "main" at all,
    # which _race_remote_main's clone below then has no branch to push.
    _git(tmp_path, "init", "-q", "--bare", "-b", "main", str(remote))

    repo = tmp_path / "gitlab"
    _init_repo(repo)
    _commit(
        repo,
        {
            "README.md": "hello\n",
            ".github/workflows/ci.yml": "name: ci\n",
        },
        "base",
    )
    _git(repo, "remote", "add", "origin", str(remote))
    _git(repo, "push", "-q", "origin", "main:main")
    # The private files of the check; the sync reads them from HEAD and never publishes them.
    _commit(
        repo,
        {ce.SETTINGS_FILE: _SETTINGS, ce.LIST_FILE: _approving(repo)},
        "private files of the check",
    )
    return repo, remote


# --------------------------------------------------------------------------
# Pure logic
# --------------------------------------------------------------------------


def test_parse_sync_trailer_finds_the_value() -> None:
    message = "sync: gitlab main\n\nSome body.\n\nGitLab-Commit: " + "a" * 40
    assert sync.parse_sync_trailer(message) == "a" * 40


def test_parse_sync_trailer_returns_none_when_absent() -> None:
    assert sync.parse_sync_trailer("Initial commit\n") is None


def test_build_sync_message_is_fixed_text_plus_trailer_only() -> None:
    sha = "b" * 40
    subject, body = sync.build_sync_message(sha)
    # The subject is fully generic — no SHA, not even a short one.
    assert subject == "sync: gitlab main"
    assert sha[:7] not in subject
    # The body is the fixed text, a blank line, and the trailer — nothing else.
    assert body == f"{sync._SYNC_TEXT}\n\n{sync.SYNC_TRAILER}: {sha}"
    assert sync.parse_sync_trailer(body) == sha
    # The only place the GitLab SHA appears at all is the trailer line.
    lines_with_sha = [line for line in f"{subject}\n\n{body}".splitlines() if sha[:7] in line]
    assert lines_with_sha == [f"{sync.SYNC_TRAILER}: {sha}"]


def test_excluded_tracked_paths_matches_shared_patterns() -> None:
    paths = [
        "analysis/crates/PREFLIGHT.md",
        ".github/workflows/ci.yml",
        "docs/superpowers/plans/x.md",
        "pyproject.toml",
    ]
    assert sync.excluded_tracked_paths(paths) == [
        "analysis/crates/PREFLIGHT.md",
        "docs/superpowers/plans/x.md",
    ]


def test_sync_needed_true_when_trees_differ() -> None:
    assert sync.sync_needed("aaa", "bbb") is True


def test_sync_needed_false_when_trees_equal() -> None:
    assert sync.sync_needed("aaa", "aaa") is False


def test_required_check_contexts_reads_only_status_check_rules() -> None:
    rules = [
        {"type": "pull_request", "parameters": {"required_approving_review_count": 0}},
        {
            "type": "required_status_checks",
            "parameters": {
                "required_status_checks": [{"context": "lint"}, {"context": "build-and-test"}],
            },
        },
        {
            "type": "required_status_checks",
            "parameters": {"required_status_checks": [{"context": "lint"}]},
        },
    ]
    assert sync.required_check_contexts(rules) == ["lint", "build-and-test"]
    assert sync.required_check_contexts([{"type": "deletion"}]) == []


def test_evaluate_checks_success_failure_and_pending() -> None:
    done = {"name": "lint", "status": "completed", "conclusion": "success"}
    skipped = {"name": "web", "status": "completed", "conclusion": "skipped"}
    running = {"name": "web", "status": "in_progress", "conclusion": None}
    failed = {"name": "web", "status": "completed", "conclusion": "failure"}
    assert sync.evaluate_checks(["lint", "web"], [done, skipped], []) == "success"
    assert sync.evaluate_checks(["lint", "web"], [done, running], []) is None
    assert sync.evaluate_checks(["lint", "web"], [done, failed], []) == "failure"
    # Not reported at all yet is pending, never success.
    assert sync.evaluate_checks(["lint", "web"], [done], []) is None
    # A legacy commit status can satisfy (or fail) a context too.
    assert (
        sync.evaluate_checks(["ci/x"], [], [{"context": "ci/x", "state": "success"}]) == "success"
    )
    assert sync.evaluate_checks(["ci/x"], [], [{"context": "ci/x", "state": "error"}]) == "failure"


def test_wait_for_checks_polls_until_settled_then_times_out() -> None:
    states = iter(
        [
            ([{"name": "lint", "status": "queued", "conclusion": None}], []),
            ([{"name": "lint", "status": "completed", "conclusion": "success"}], []),
        ],
    )
    sleeps: list[float] = []
    with mock.patch.object(sync, "commit_check_state", side_effect=lambda *_a: next(states)):
        outcome = sync.wait_for_checks(
            "o/r",
            "sha",
            ["lint"],
            "x",
            timeout=100,
            interval=5,
            sleep=sleeps.append,
            clock=lambda: 0.0,
        )
    assert outcome == "success"
    assert sleeps == [5]

    ticks = iter([0.0, 50.0, 101.0])
    pending = ([{"name": "lint", "status": "in_progress", "conclusion": None}], [])
    with mock.patch.object(sync, "commit_check_state", return_value=pending):
        outcome = sync.wait_for_checks(
            "o/r",
            "sha",
            ["lint"],
            "x",
            timeout=100,
            interval=5,
            sleep=lambda _s: None,
            clock=lambda: next(ticks),
        )
    assert outcome == "timeout"


# --------------------------------------------------------------------------
# Git plumbing (local bare remote, no network)
# --------------------------------------------------------------------------


def test_build_filtered_tree_excludes_matched_paths(tmp_path: Path) -> None:
    repo, _remote = _make_repo_with_remote(tmp_path)
    _commit(
        repo,
        {"analysis/crates/PREFLIGHT.md": "scan\n"},
        "add excluded path",
    )

    tree_sha = sync.build_filtered_tree(repo, "HEAD")
    names = _git(repo, "ls-tree", "-r", "--name-only", tree_sha).stdout.splitlines()

    assert "analysis/crates/PREFLIGHT.md" not in names
    assert "README.md" in names
    assert ".github/workflows/ci.yml" in names


def _tree_names(repo: Path, tree: str) -> list[str]:
    """Every path in `tree`, unquoted."""
    out = subprocess.run(
        ["git", "ls-tree", "-r", "-z", "--name-only", tree],
        cwd=repo,
        check=True,
        capture_output=True,
    ).stdout
    return [os.fsdecode(name) for name in out.split(b"\0") if name]


@pytest.mark.skipif(sys.platform != "linux", reason="other systems refuse some of these names")
@pytest.mark.parametrize(
    "name",
    [
        "gr\u00f6\u00dfe.md",
        'a "quoted" name.md',
        "a\ttab.md",
        "a\nnewline.md",
        "a\rreturn.md",
        "back\\slash.md",
        os.fsdecode(b"latin-\xf6.md"),
    ],
    ids=["non-ascii", "quote", "tab", "newline", "carriage-return", "backslash", "not-utf8"],
)
def test_build_filtered_tree_handles_names_git_would_quote(tmp_path: Path, name: str) -> None:
    """A private path git prints quoted is removed; a public one of that name stays."""
    repo, _remote = _make_repo_with_remote(tmp_path)
    _commit(repo, {f"analysis/{name}": "private\n", f"docs/{name}": "public\n"}, "add")

    names = _tree_names(repo, sync.build_filtered_tree(repo, "HEAD"))

    assert sorted(names) == sorted([".github/workflows/ci.yml", "README.md", f"docs/{name}"])


def test_sync_refuses_a_tree_that_still_holds_an_excluded_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The written tree is read again: a removal that did nothing stops the sync."""
    repo, remote = _make_repo_with_remote(tmp_path)
    _commit(repo, {"analysis/kept.md": "private\n"}, "add excluded path")
    monkeypatch.setattr(sync, "excluded_tracked_paths", lambda _tracked: [])

    with pytest.raises(sync.SyncError, match=r"analysis/kept\.md"):
        sync.build_filtered_tree(repo, "HEAD")

    monkeypatch.chdir(repo)
    monkeypatch.setenv("GITHUB_TOKEN", "")
    assert sync.main(["--remote", "origin", "--push-remote", "origin"]) == 1
    assert "analysis/kept.md" in capsys.readouterr().out
    assert "sync/gitlab" not in _git(remote, "for-each-ref", "--format=%(refname)").stdout


def test_build_filtered_tree_does_not_touch_working_tree_or_real_index(
    tmp_path: Path,
) -> None:
    repo, _remote = _make_repo_with_remote(tmp_path)
    _commit(repo, {"analysis/crates/PREFLIGHT.md": "scan\n"}, "add excluded path")

    status_before = _git(repo, "status", "--porcelain").stdout
    sync.build_filtered_tree(repo, "HEAD")
    status_after = _git(repo, "status", "--porcelain").stdout

    assert status_before == status_after == ""
    # The excluded file is still on disk and still tracked in the real index —
    # only the throwaway tree omits it.
    assert (repo / "analysis" / "crates" / "PREFLIGHT.md").exists()
    assert "analysis/crates/PREFLIGHT.md" in _git(repo, "ls-files").stdout.splitlines()


def test_no_op_when_filtered_tree_equals_remote_tree(tmp_path: Path) -> None:
    repo, _remote = _make_repo_with_remote(tmp_path)
    # HEAD already equals what's published (no excluded paths present).

    result = subprocess.run(
        [sys.executable, str(_SCRIPT), "--remote", "origin", "--dry-run"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "up to date" in result.stdout


def test_dry_run_prints_tree_and_trailer_without_pushing(tmp_path: Path) -> None:
    repo, remote = _make_repo_with_remote(tmp_path)
    head_sha = _commit(repo, {"python/spectrafit_core/fit.py": "# new\n"}, "add file")

    result = subprocess.run(
        [sys.executable, str(_SCRIPT), "--remote", "origin", "--dry-run"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "DRY RUN" in result.stdout
    assert f"{sync.SYNC_TRAILER}: {head_sha}" in result.stdout
    # Nothing pushed: the bare remote's refs/heads/sync/gitlab must not exist.
    refs = _git(remote, "for-each-ref", "--format=%(refname)").stdout
    assert "refs/heads/sync/gitlab" not in refs


def _build_sync_commit(repo: Path) -> tuple[str, str, str]:
    """(commit sha, parent sha, gitlab head sha) of a freshly built sync commit."""
    parent_sha = _git(repo, "rev-parse", "origin/main").stdout.strip()
    tree_sha = sync.build_filtered_tree(repo, "HEAD")
    head_sha = _git(repo, "rev-parse", "HEAD").stdout.strip()
    subject, body = sync.build_sync_message(head_sha)
    date = sync.commit_date(repo, "HEAD")
    commit_sha = sync.commit_sync_tree(repo, tree_sha, parent_sha, subject, body, date)
    return commit_sha, parent_sha, head_sha


def test_commit_sync_tree_parents_on_remote_and_carries_trailer(tmp_path: Path) -> None:
    repo, _remote = _make_repo_with_remote(tmp_path)
    _commit(repo, {"analysis/crates/PREFLIGHT.md": "scan\n"}, "add excluded path")

    commit_sha, parent_sha, head_sha = _build_sync_commit(repo)

    parents = _git(repo, "log", "-1", "--format=%P", commit_sha).stdout.strip()
    assert parents == parent_sha
    message = _git(repo, "log", "-1", "--format=%B", commit_sha).stdout
    assert sync.parse_sync_trailer(message) == head_sha


def _secret_gitlab_commit(repo: Path) -> str:
    """A GitLab HEAD commit whose author, committer and message must never leak."""
    _write(repo, {"python/spectrafit_core/fit.py": "# new\n"})
    _write(repo, {ce.LIST_FILE: _approving(repo)})
    _git(repo, "add", "-A")
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Secret Person",
        "GIT_AUTHOR_EMAIL": "secret@example.org",
        "GIT_COMMITTER_NAME": "Secret Person",
        "GIT_COMMITTER_EMAIL": "secret@example.org",
    }
    _git(repo, "commit", "-q", "-m", "feat: SECRET-MARKER\n\nInternal detail SECRET-BODY.", env=env)
    return _git(repo, "rev-parse", "HEAD").stdout.strip()


def _assert_anonymous(repo: Path, commit_sha: str, gitlab_sha: str) -> None:
    identity = _git(repo, "log", "-1", "--format=%an|%ae|%cn|%ce", commit_sha).stdout.strip()
    assert identity.split("|") == [*_BOT, *_BOT]
    message = _git(repo, "log", "-1", "--format=%B", commit_sha).stdout.strip()
    assert message == f"sync: gitlab main\n\n{sync._SYNC_TEXT}\n\n{sync.SYNC_TRAILER}: {gitlab_sha}"
    # Raw object and the `--format=full` view: no GitLab author, committer,
    # message or developer identity anywhere.
    raw = _git(repo, "cat-file", "-p", commit_sha).stdout
    full = _git(repo, "log", "-1", "--format=full", commit_sha).stdout
    for leak in ("Secret Person", "secret@example.org", "SECRET", "Leaky Dev", "leaky@example.org"):
        assert leak not in raw, leak
        assert leak not in full, leak


def test_commit_sync_tree_is_anonymous_whatever_the_environment(
    tmp_path: Path,
    monkeypatch,
) -> None:
    repo, _remote = _make_repo_with_remote(tmp_path)
    gitlab_sha = _secret_gitlab_commit(repo)
    # A developer or runner identity in the environment must not reach the commit.
    for key, value in {
        "GIT_AUTHOR_NAME": "Leaky Dev",
        "GIT_AUTHOR_EMAIL": "leaky@example.org",
        "GIT_COMMITTER_NAME": "Leaky Dev",
        "GIT_COMMITTER_EMAIL": "leaky@example.org",
        "GIT_AUTHOR_DATE": "2001-01-01T00:00:00Z",
    }.items():
        monkeypatch.setenv(key, value)

    commit_sha, _parent, head_sha = _build_sync_commit(repo)

    assert head_sha == gitlab_sha
    _assert_anonymous(repo, commit_sha, gitlab_sha)
    dates = _git(repo, "log", "-1", "--format=%aI|%cI", commit_sha).stdout.strip().split("|")
    assert dates == [sync.commit_date(repo, gitlab_sha)] * 2


def test_commit_sync_tree_is_reproducible(tmp_path: Path) -> None:
    repo, _remote = _make_repo_with_remote(tmp_path)
    _commit(repo, {"python/spectrafit_core/fit.py": "# new\n"}, "add file")

    first, _p1, _h1 = _build_sync_commit(repo)
    second, _p2, _h2 = _build_sync_commit(repo)

    # Same tree, parent and GitLab SHA -> same commit SHA, so a rerun after a
    # check timeout resumes on the commit CI already ran against.
    assert first == second


def test_push_sync_branch_pushes_to_the_bare_remote(tmp_path: Path) -> None:
    repo, remote = _make_repo_with_remote(tmp_path)
    _commit(repo, {"analysis/crates/PREFLIGHT.md": "scan\n"}, "add excluded path")

    commit_sha, _parent, _head = _build_sync_commit(repo)

    # A bare local remote accepts a plain push with no auth needed (in CI the
    # push remote is the deploy-key SSH remote), so this proves the mechanics.
    sync.push_sync_branch(repo, "origin", commit_sha, "sync/gitlab")

    pushed_sha = _git(remote, "rev-parse", "refs/heads/sync/gitlab").stdout.strip()
    assert pushed_sha == commit_sha


def _race_remote_main(tmp_path: Path, remote: Path) -> str:
    """Advance the bare remote's main from a second clone (a contribution merged meanwhile)."""
    other = tmp_path / "other"
    # -b main: same independence from init.defaultBranch as _make_repo_with_remote
    # above — a plain `clone` without it checks out whatever HEAD the remote
    # happens to have, and the push below assumes it is "main".
    _git(tmp_path, "clone", "-q", "-b", "main", str(remote), str(other))
    _git(other, "config", "user.email", "other@example.invalid")
    _git(other, "config", "user.name", "Other")
    sha = _commit(other, {"CONTRIBUTING.md": "hi\n"}, "docs: outside contribution")
    _git(other, "push", "-q", "origin", "main")
    return sha


def test_land_fast_forward_refuses_a_non_fast_forward(tmp_path: Path) -> None:
    repo, remote = _make_repo_with_remote(tmp_path)
    _commit(repo, {"python/spectrafit_core/fit.py": "# new\n"}, "add file")
    commit_sha, _parent, _head = _build_sync_commit(repo)
    racing_sha = _race_remote_main(tmp_path, remote)

    with pytest.raises(subprocess.CalledProcessError):
        sync.land_fast_forward(repo, "origin", commit_sha, "main")
    assert _git(remote, "rev-parse", "refs/heads/main").stdout.strip() == racing_sha


# --------------------------------------------------------------------------
# GitHub REST — network mocked out entirely.
# --------------------------------------------------------------------------


def test_sync_pr_creates_when_no_open_pr_exists() -> None:
    created = {"number": 42, "node_id": "PR_kwID", "html_url": "https://example.invalid/42"}
    with (
        mock.patch.object(sync, "find_open_sync_pr", return_value=None) as find_mock,
        mock.patch.object(sync, "create_sync_pr", return_value=created) as create_mock,
        mock.patch.object(sync, "update_sync_pr") as update_mock,
    ):
        pr = sync.sync_pr(
            "Anselmoo/SpectraFit-Core",
            "sync/gitlab",
            "main",
            "sync: gitlab main",
            "GitLab-Commit: " + "a" * 40,
            token="x",
        )
    assert pr == created
    find_mock.assert_called_once()
    create_mock.assert_called_once()
    update_mock.assert_not_called()


def test_sync_pr_updates_when_an_open_pr_already_exists() -> None:
    existing = {"number": 7, "node_id": "PR_old", "html_url": "https://example.invalid/7"}
    updated = {"number": 7, "node_id": "PR_old", "html_url": "https://example.invalid/7"}
    with (
        mock.patch.object(sync, "find_open_sync_pr", return_value=existing),
        mock.patch.object(sync, "create_sync_pr") as create_mock,
        mock.patch.object(sync, "update_sync_pr", return_value=updated) as update_mock,
    ):
        pr = sync.sync_pr(
            "Anselmoo/SpectraFit-Core",
            "sync/gitlab",
            "main",
            "sync: gitlab main",
            "GitLab-Commit: " + "b" * 40,
            token="x",
        )
    assert pr == updated
    create_mock.assert_not_called()
    update_mock.assert_called_once()


def test_no_github_merge_api_is_used_anywhere() -> None:
    """Landing is a fast-forward push; a GitHub (squash) merge would re-author the commit."""
    source = _SCRIPT.read_text(encoding="utf-8")
    for forbidden in ("enablePullRequestAutoMerge", "mergePullRequest", "/merge", '"SQUASH"'):
        assert forbidden not in source, forbidden


def test_find_open_sync_pr_returns_none_for_empty_list() -> None:
    with mock.patch.object(sync, "_api_request", return_value=(200, [])):
        assert sync.find_open_sync_pr("o/r", "o", "sync/gitlab", "main", token="x") is None


def test_find_open_sync_pr_raises_sync_error_on_bad_status() -> None:
    with mock.patch.object(sync, "_api_request", return_value=(500, {"message": "boom"})):
        try:
            sync.find_open_sync_pr("o/r", "o", "sync/gitlab", "main", token="x")
        except sync.SyncError as exc:
            assert "500" in str(exc)
        else:
            raise AssertionError("expected SyncError")


# --------------------------------------------------------------------------
# CLI: --no-pr skips PR create/update and the landing entirely.
# --------------------------------------------------------------------------


def test_no_pr_flag_pushes_but_skips_pr(tmp_path: Path, monkeypatch) -> None:
    repo, remote = _make_repo_with_remote(tmp_path)
    _commit(
        repo,
        {
            "analysis/crates/PREFLIGHT.md": "scan\n",
            "python/spectrafit_core/fit.py": "# new\n",
        },
        "add excluded path and a real change",
    )
    monkeypatch.setenv("GITHUB_TOKEN", "fake-token-for-local-bare-remote")

    result = subprocess.run(
        [
            sys.executable,
            str(_SCRIPT),
            "--remote",
            "origin",
            "--push-remote",
            "origin",
            "--no-pr",
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "--no-pr set" in result.stdout
    refs = _git(remote, "for-each-ref", "--format=%(refname)").stdout
    assert "refs/heads/sync/gitlab" in refs


# --------------------------------------------------------------------------
# main(): the whole forward path against a local bare "mirror" — PR API and
# check polling mocked, git push/fetch real. The push remote is the same bare
# repo (in CI it is the deploy-key SSH remote to the same GitHub repository).
# --------------------------------------------------------------------------


def _run_main(repo: Path, monkeypatch, *extra: str) -> int:
    monkeypatch.chdir(repo)
    monkeypatch.setenv("GITHUB_TOKEN", "fake-token-for-local-bare-remote")
    return sync.main(["--remote", "origin", "--push-remote", "origin", *extra])


@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize(
    ("files", "reported"),
    [
        ({"docs/a.md": "x\nran on bigbox\n"}, "host: docs/a.md:2"),
        ({"docs/a.md": "2026-01-02 03:04:05 x\n" * 3}, "log: docs/a.md:1"),
        ({"docs/run.log": "x\n"}, "log: docs/run.log"),
        ({"docs/b.md": "x\n"}, "unlisted: docs/b.md"),
        (
            {"docs/b.md": "x\n", ce.LIST_FILE: f"{ce.NEW_MARKER}\ndocs/b.md\n"},
            "unapproved: docs/b.md",
        ),
        ({ce.SETTINGS_FILE: ""}, f"{ce.SETTINGS_FILE}: patterns.host is missing"),
    ],
)
def test_main_sends_nothing_when_the_export_is_refused(
    tmp_path: Path,
    monkeypatch,
    capsys,
    files: dict[str, str],
    reported: str,
    dry_run: bool,
) -> None:
    repo, remote = _make_repo_with_remote(tmp_path)
    _commit(repo, {"python/spectrafit_core/fit.py": "# new\n", **files}, "a change")
    before = _git(remote, "for-each-ref").stdout

    with mock.patch.object(sync, "sync_pr") as pr_mock:
        assert _run_main(repo, monkeypatch, *["--dry-run"] * dry_run) == 1

    out = capsys.readouterr().out
    assert "REFUSED" in out
    assert reported in out
    assert "bigbox" not in out
    assert _git(remote, "for-each-ref").stdout == before
    pr_mock.assert_not_called()


@pytest.mark.parametrize(("later", "sent"), [("later\n", True), ("on bigbox\n", False)])
def test_an_approved_file_that_changed_is_sent_only_without_a_finding(
    tmp_path: Path,
    monkeypatch,
    capsys,
    later: str,
    sent: bool,
) -> None:
    repo, remote = _make_repo_with_remote(tmp_path)
    _commit(repo, {"docs/a.md": "approved\n"}, "approved")
    _commit(repo, {"docs/a.md": later, ce.LIST_FILE: _approving(repo)}, "later")
    before = _git(remote, "for-each-ref").stdout

    assert (_run_main(repo, monkeypatch, "--no-pr") == 0) is sent

    assert "bigbox" not in capsys.readouterr().out
    assert (_git(remote, "for-each-ref").stdout != before) is sent


def test_main_does_not_show_the_text_of_an_error_nobody_expected(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    repo, _remote = _make_repo_with_remote(tmp_path)
    _commit(repo, {"docs/a.md": "x\n"}, "a change")
    with mock.patch.object(sync, "check_commit", side_effect=ValueError("hidden")):
        assert _run_main(repo, monkeypatch) == 1
    out = capsys.readouterr().out
    assert "REFUSED" in out
    assert "unexpected ValueError" in out
    assert "hidden" not in out


@pytest.mark.parametrize("staged", [False, True])
def test_the_copy_holds_the_commit_and_not_the_working_tree(tmp_path: Path, staged: bool) -> None:
    repo, _remote = _make_repo_with_remote(tmp_path)
    head = _commit(repo, {"docs/a.md": "committed\n"}, "a change")
    tree = sync.build_filtered_tree(repo, head)
    _write(repo, {"docs/a.md": "bigbox, not committed\n", "docs/contrib.md": "x\n"})
    if staged:
        _git(repo, "add", "-A")
    assert sync.build_filtered_tree(repo, "HEAD") == tree
    assert _git(repo, "show", f"{tree}:docs/a.md").stdout == "committed\n"


@pytest.mark.parametrize("name", [ce.SETTINGS_FILE, ce.LIST_FILE])
def test_main_sends_nothing_without_the_private_files(
    tmp_path: Path,
    monkeypatch,
    capsys,
    name: str,
) -> None:
    """A copy in the working tree does not count: the commit has to hold them."""
    repo, remote = _make_repo_with_remote(tmp_path)
    _git(repo, "rm", "-q", "--cached", name)
    _git(repo, "commit", "-q", "-m", "without")
    _write(repo, {"python/spectrafit_core/fit.py": "# new\n"})
    _git(repo, "add", "python")
    _git(repo, "commit", "-q", "-m", "a change")

    assert _run_main(repo, monkeypatch) == 1
    assert f"{name} is missing" in capsys.readouterr().out
    assert "refs/heads/sync/gitlab" not in _git(remote, "for-each-ref").stdout


def test_main_lands_the_anonymous_commit_by_fast_forward_after_green_checks(
    tmp_path: Path,
    monkeypatch,
) -> None:
    repo, remote = _make_repo_with_remote(tmp_path)
    old_main = _git(remote, "rev-parse", "refs/heads/main").stdout.strip()
    gitlab_sha = _secret_gitlab_commit(repo)
    monkeypatch.setenv("GIT_AUTHOR_NAME", "Leaky Dev")
    monkeypatch.setenv("GIT_COMMITTER_EMAIL", "leaky@example.org")

    with (
        mock.patch.object(sync, "sync_pr", return_value={"number": 1}) as pr_mock,
        mock.patch.object(sync, "required_checks", return_value=["lint"]),
        mock.patch.object(sync, "wait_for_checks", return_value="success") as wait_mock,
    ):
        rc = _run_main(repo, monkeypatch)

    assert rc == 0
    landed = _git(remote, "rev-parse", "refs/heads/main").stdout.strip()
    synced = _git(remote, "rev-parse", "refs/heads/sync/gitlab").stdout.strip()
    # The exact commit CI checked is what lands — no merge, no rewrite.
    assert landed == synced
    assert wait_mock.call_args.args[1] == landed
    assert _git(remote, "rev-parse", f"{landed}^").stdout.strip() == old_main
    _assert_anonymous(remote, landed, gitlab_sha)
    # The PR title/body carry the same fixed subject and trailer, nothing more.
    _repo, _branch, _base, subject, body, _token = pr_mock.call_args.args
    assert subject == "sync: gitlab main"
    assert "SECRET" not in body

    # A second run with nothing new on GitLab is a clean no-op: no PR at all.
    with mock.patch.object(sync, "sync_pr") as pr_again:
        assert _run_main(repo, monkeypatch) == 0
    pr_again.assert_not_called()


@pytest.mark.parametrize(
    ("contexts", "outcome", "expected_rc"),
    [
        (["lint"], "failure", 1),
        ([], "success", 1),  # no required check configured -> refuse, never land unguarded
        (["lint"], "timeout", 0),  # leave the PR open; the rerun resumes
    ],
)
def test_main_does_not_land_without_green_required_checks(
    tmp_path: Path,
    monkeypatch,
    contexts: list[str],
    outcome: str,
    expected_rc: int,
) -> None:
    repo, remote = _make_repo_with_remote(tmp_path)
    old_main = _git(remote, "rev-parse", "refs/heads/main").stdout.strip()
    _commit(repo, {"python/spectrafit_core/fit.py": "# new\n"}, "add file")

    with (
        mock.patch.object(sync, "sync_pr", return_value={"number": 1}),
        mock.patch.object(sync, "required_checks", return_value=contexts),
        mock.patch.object(sync, "wait_for_checks", return_value=outcome),
    ):
        rc = _run_main(repo, monkeypatch)

    assert rc == expected_rc
    assert _git(remote, "rev-parse", "refs/heads/main").stdout.strip() == old_main


def test_main_aborts_when_main_moved_while_checks_ran(tmp_path: Path, monkeypatch) -> None:
    repo, remote = _make_repo_with_remote(tmp_path)
    _commit(repo, {"python/spectrafit_core/fit.py": "# new\n"}, "add file")
    racing: list[str] = []

    def _race_then_succeed(*_args, **_kwargs) -> str:
        racing.append(_race_remote_main(tmp_path, remote))
        return "success"

    with (
        mock.patch.object(sync, "sync_pr", return_value={"number": 1}),
        mock.patch.object(sync, "required_checks", return_value=["lint"]),
        mock.patch.object(sync, "wait_for_checks", side_effect=_race_then_succeed),
    ):
        rc = _run_main(repo, monkeypatch)

    assert rc == 1
    # The contribution that landed meanwhile is untouched — never force-pushed over.
    assert _git(remote, "rev-parse", "refs/heads/main").stdout.strip() == racing[0]


def test_bot_identity_is_one_github_app_bot_everywhere() -> None:
    """Sync, snapshot and backport commit as the same GitHub App bot account.

    A ``<id>+<slug>[bot]@users.noreply.github.com`` address makes GitHub
    attribute the commit to the App's bot user instead of showing an
    unverified, unlinked e-mail (which the main ruleset treats as an
    unattributed change). All three writers must agree on it.
    """
    import re

    root = Path(__file__).resolve().parents[2]
    name, email = _BOT
    assert re.fullmatch(r"\d+\+[a-z0-9-]+\[bot\]@users\.noreply\.github\.com", email), email
    assert email.split("+", 1)[1].startswith(name.removesuffix("[bot]")), (name, email)
    for rel in ("scripts/publish_snapshot.sh", ".gitlab/75-backport.yml"):
        text = (root / rel).read_text()
        assert f'git config user.email "{email}"' in text, rel
        assert f'git config user.name "{name}"' in text, rel


# --------------------------------------------------------------------------
# sync_guard: never roll GitHub back, never sync over un-backported work.
# --------------------------------------------------------------------------


def _push_to_remote(
    tmp_path: Path,
    remote: Path,
    files: dict[str, str],
    message: str,
    committer: str = "noreply@github.com",
) -> str:
    """Commit on the mirror's main from a throwaway clone (GitHub-side work)."""
    clone = tmp_path / f"clone-{len(list(tmp_path.glob('clone-*')))}"
    _git(tmp_path, "clone", "-q", str(remote), str(clone))
    _git(clone, "config", "user.email", "contrib@example.org")
    _git(clone, "config", "user.name", "Contributor")
    sha = _commit(clone, files, message, committer)
    _git(clone, "push", "-q", "origin", "HEAD:main")
    return sha


def _sync_boundary_on_remote(
    tmp_path: Path,
    remote: Path,
    files: dict[str, str],
    gitlab_sha: str,
) -> str:
    return _push_to_remote(
        tmp_path,
        remote,
        files,
        f"sync: gitlab main\n\nGitLab-Commit: {gitlab_sha}",
        _BOT[1],
    )


def test_stale_pipeline_does_not_roll_github_back(tmp_path: Path, monkeypatch, capsys) -> None:
    repo, remote = _make_repo_with_remote(tmp_path)
    older = _commit(repo, {"a.txt": "2\n"}, "g2")
    newer = _commit(repo, {"a.txt": "3\n"}, "g3")
    _sync_boundary_on_remote(tmp_path, remote, {"a.txt": "3\n"}, newer)
    _git(repo, "checkout", "-q", "--detach", older)  # the late, older pipeline

    assert _run_main(repo, monkeypatch, "--dry-run") == 0
    out = capsys.readouterr().out
    assert "stale" in out
    assert "DRY RUN" not in out
    assert "refs/heads/sync/gitlab" not in _git(remote, "for-each-ref").stdout


def test_sync_refuses_while_github_work_is_not_backported(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    repo, remote = _make_repo_with_remote(tmp_path)
    synced = _commit(repo, {"a.txt": "2\n"}, "g2")
    _sync_boundary_on_remote(tmp_path, remote, {"a.txt": "2\n"}, synced)
    contribution = _push_to_remote(
        tmp_path,
        remote,
        {"docs.md": "contributed\n"},
        "docs: contribution",
    )
    _commit(repo, {"b.txt": "gitlab-only\n"}, "g3")  # GitLab moved on without it

    assert _run_main(repo, monkeypatch, "--dry-run") == 1
    out = capsys.readouterr().out
    assert "REFUSED" in out
    assert "backport:github" in out
    assert f"{contribution[:10]} docs: contribution" in out
    assert "refs/heads/sync/gitlab" not in _git(remote, "for-each-ref").stdout

    # Once backport:github has landed it on GitLab, the sync goes ahead.
    _git(repo, "fetch", "-q", "origin", "main")
    _git(repo, "cherry-pick", "-x", contribution)
    assert _run_main(repo, monkeypatch, "--dry-run") == 0
    assert "REFUSED" not in capsys.readouterr().out


@pytest.mark.parametrize("committer", ["noreply@github.com", _BOT[1]], ids=["github", "forged"])
def test_a_quoted_line_does_not_let_the_sync_revert_the_commit(
    tmp_path: Path,
    monkeypatch,
    capsys,
    committer: str,
) -> None:
    repo, remote = _make_repo_with_remote(tmp_path)
    synced = _commit(repo, {"a.txt": "2\n"}, "g2")
    _sync_boundary_on_remote(tmp_path, remote, {"a.txt": "2\n"}, synced)
    message = f"docs: contribution\n\nGitLab-Commit: {synced}"
    files = {"docs.md": "contributed\n"}
    contribution = _push_to_remote(tmp_path, remote, files, message, committer)
    _commit(repo, {"b.txt": "gitlab-only\n"}, "g3")

    assert _run_main(repo, monkeypatch, "--dry-run") == 1
    out = capsys.readouterr().out
    assert "REFUSED" in out
    assert f"{contribution[:10]} docs: contribution" in out


def test_a_mirror_whose_syncs_are_not_recognised_is_not_overwritten(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    """The line is there and the identity is another one: that is no mirror before its first sync."""
    repo, remote = _make_repo_with_remote(tmp_path)
    synced = _commit(repo, {"a.txt": "2\n"}, "g2")
    message = f"sync: gitlab main\n\nGitLab-Commit: {synced}"
    _push_to_remote(tmp_path, remote, {"a.txt": "2\n"}, message, "other@example.org")
    _commit(repo, {"b.txt": "gitlab-only\n"}, "g3")
    assert _run_main(repo, monkeypatch, "--dry-run") == 1
    assert "REFUSED" in capsys.readouterr().out


def test_a_sync_is_recognised_after_a_file_became_private(tmp_path: Path) -> None:
    """What is published today does not decide what an earlier sync was."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    source = _commit(repo, {"a.txt": "1\n", "b.txt": "1\n"}, "gitlab")
    _git(repo, "rm", "-q", "b.txt")
    message = f"sync\n\nGitLab-Commit: {source}"
    assert sync.sync_source(repo, _commit(repo, {}, message, _BOT[1])) == source
    assert sync.sync_source(repo, _commit(repo, {"a.txt": "2\n"}, message, _BOT[1])) is None
    assert sync.sync_source(repo, _commit(repo, {"a.txt": "1\n"}, message, "x@example.org")) is None
    short = "sync\n\nGitLab-Commit: abc"
    assert sync.sync_source(repo, _commit(repo, {"a.txt": "3\n"}, short, _BOT[1])) is None


def test_sync_pr_is_opened_as_a_draft() -> None:
    """A draft PR has no merge button: nobody can squash (re-author) the sync."""
    with mock.patch.object(sync, "_api_request", return_value=(201, {"number": 9})) as api:
        sync.create_sync_pr("o/r", "sync/gitlab", "main", "sync: gitlab main", "body", "t")
    assert api.call_args.kwargs["payload"]["draft"] is True


def test_up_to_date_pipeline_is_not_refused_while_a_backport_is_pending(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    """A GitLab commit outside the publish scope changes nothing on GitHub: stay quiet."""
    repo, remote = _make_repo_with_remote(tmp_path)
    synced = _commit(repo, {"docs/a.md": "2\n"}, "g2")
    _sync_boundary_on_remote(tmp_path, remote, {"docs/a.md": "2\n"}, synced)
    contribution = _push_to_remote(
        tmp_path,
        remote,
        {"docs/contrib.md": "contributed\n"},
        "docs: contribution",
    )
    # GitLab took the content in its own commit together with a private-only
    # file: the published trees are equal, but the patch differs, so the
    # patch-id match does not recognise it as backported.
    _commit(
        repo,
        {"docs/contrib.md": "contributed\n", "analysis/notes.md": "private\n"},
        "GitLab: contribution folded in with private notes",
    )
    assert contribution  # the GitHub-side commit stays "un-backported" by patch id

    assert _run_main(repo, monkeypatch, "--dry-run") == 0
    out = capsys.readouterr().out
    assert "up to date" in out
    assert "REFUSED" not in out


def test_a_git_failure_in_the_guard_is_reported_not_raised(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    repo, _remote = _make_repo_with_remote(tmp_path)
    _commit(repo, {"python/spectrafit_core/fit.py": "# new\n"}, "add file")  # a sync is needed
    boom = subprocess.CalledProcessError(128, ["git", "rev-list"], stderr="fatal: bad object")
    with mock.patch.object(sync, "sync_guard", side_effect=boom):
        assert _run_main(repo, monkeypatch, "--dry-run") == 1
    assert (
        "publish_sync: FAILED to check the sync boundary — fatal: bad object"
        in capsys.readouterr().out
    )


# --- the status of the full pipeline ----------------------------------------------


def _mark(repo: Path, monkeypatch, answer: int = 201) -> tuple[int, list[tuple]]:
    """Run ``--mark-tested`` and return its exit code with the calls to GitHub."""
    calls: list[tuple] = []

    def api(url: str, token: str, method: str = "GET", payload: dict | None = None) -> tuple:
        calls.append((method, url.partition("/statuses/")[2], token, payload))
        return answer, {}

    monkeypatch.setattr(sync, "_api_request", api)
    monkeypatch.setenv("GITHUB_STATUS_TOKEN", "status-token")
    return _run_main(repo, monkeypatch, "--mark-tested"), calls


def test_the_commit_that_was_synced_from_head_is_marked(tmp_path: Path, monkeypatch) -> None:
    """Also when a newer state has landed since, and never another commit."""
    repo, remote = _make_repo_with_remote(tmp_path)
    tested = _commit(repo, {"a.txt": "2\n"}, "g2")
    newer = _commit(repo, {"a.txt": "3\n"}, "g3")
    marked = _sync_boundary_on_remote(tmp_path, remote, {"a.txt": "2\n"}, tested)
    _sync_boundary_on_remote(tmp_path, remote, {"a.txt": "3\n"}, newer)
    before = _git(remote, "for-each-ref").stdout
    _git(repo, "checkout", "-q", "--detach", tested)

    code, calls = _mark(repo, monkeypatch)
    assert code == 0
    ((method, sha, token, payload),) = calls
    assert (method, sha, token) == ("POST", marked, "status-token")
    assert payload["state"] == "success"
    assert payload["context"] == sync.TESTED_CONTEXT
    assert tested not in str(payload), "nothing of GitLab but the fact"
    assert _git(remote, "for-each-ref").stdout == before


@pytest.mark.parametrize(
    ("content", "committer"),
    [(None, ""), ("2\n", "noreply@github.com"), ("changed\n", _BOT[1])],
    ids=["not synced", "other committer", "other content"],
)
def test_no_other_commit_is_marked(
    tmp_path: Path,
    monkeypatch,
    content: str | None,
    committer: str,
) -> None:
    repo, remote = _make_repo_with_remote(tmp_path)
    head = _commit(repo, {"a.txt": "2\n"}, "g2")
    if content is not None:
        message = f"sync: gitlab main\n\nGitLab-Commit: {head}"
        _push_to_remote(tmp_path, remote, {"a.txt": content}, message, committer)
    assert _mark(repo, monkeypatch) == (0, [])


def test_a_status_that_github_refuses_is_red(tmp_path: Path, monkeypatch) -> None:
    repo, remote = _make_repo_with_remote(tmp_path)
    head = _commit(repo, {"a.txt": "2\n"}, "g2")
    _sync_boundary_on_remote(tmp_path, remote, {"a.txt": "2\n"}, head)
    assert _mark(repo, monkeypatch, answer=403)[0] == 1
    monkeypatch.delenv("GITHUB_STATUS_TOKEN")
    assert _run_main(repo, monkeypatch, "--mark-tested") == 1


def test_the_release_asks_for_the_same_status_from_the_same_bot() -> None:
    import release_check  # ty: ignore[unresolved-import]

    assert release_check.TESTED_CONTEXT == sync.TESTED_CONTEXT
    assert release_check.SYNC_COMMITTER == sync._BOT_EMAIL
