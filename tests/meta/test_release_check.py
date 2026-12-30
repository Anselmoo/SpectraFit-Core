"""The checks of a release: ``scripts/release_check.py``.

The index is a local server in every test. Nothing here can reach a network: a connection to any
other address fails the test.
"""

from __future__ import annotations

import io
import json
import re
import socket
import subprocess
import sys
import tarfile
import threading
import zipfile
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import release_check as release  # ty: ignore[unresolved-import]
from stamp_dev_version import Refusal  # ty: ignore[unresolved-import]

VERSION = "1.2.0a1"
_SUMS = {"a.whl": "a" * 64, "b.whl": "b" * 64, "c.tar.gz": "c" * 64}
_TEXT = "\n".join(f"{digest}  {name}" for name, digest in _SUMS.items())


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse every connection that does not stay on this machine."""
    connect = socket.socket.connect

    def local(self: socket.socket, address: tuple) -> None:
        assert address[0] == "127.0.0.1", f"a connection to {address}"
        connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", local)


class _Index:
    """An index that gives its answers in turn and repeats the last one.

    Attributes:
        answers: Status and files of each answer; ``None`` for the files is an answer without JSON.
        paths: What was asked for.
    """

    def __init__(self) -> None:
        self.answers: list[tuple[int, dict[str, str] | None]] = []
        self.paths: list[str] = []


@pytest.fixture
def index(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Index]:
    """A server in place of both indexes, and no waiting between attempts."""
    state = _Index()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            state.paths.append(self.path)
            status, files = state.answers[min(len(state.paths), len(state.answers)) - 1]
            urls = [
                {"filename": name, "digests": {"sha256": digest}}
                for name, digest in (files or {}).items()
            ]
            body = json.dumps({"urls": urls}).encode() if files is not None else b"<html>"
            self.send_response(status)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    monkeypatch.setattr(release, "INDEXES", {"testpypi": base, "pypi": base})
    monkeypatch.setattr(release, "_sleep", lambda _seconds: None)
    monkeypatch.setenv("SUMS", _TEXT)
    yield state
    server.shutdown()
    server.server_close()


def _some(*names: str, **changed: str) -> dict[str, str]:
    return {**{name: _SUMS[name] for name in names}, **changed}


# The state of the index before an upload. One row per state of the version there:
#   absent                          -> upload
#   some of the files, all equal    -> upload the rest (an upload was interrupted)
#   all files, all equal            -> green, no upload
#   a file with another content     -> red
#   a file that was not built       -> red
@pytest.mark.parametrize(
    ("answer", "upload"),
    [
        ((404, None), "true"),
        ((200, {}), "true"),
        ((200, _some("a.whl")), "true"),
        ((200, _some("a.whl", "b.whl")), "true"),
        ((200, _SUMS), "false"),
    ],
)
def test_what_is_missing_on_the_index_is_uploaded(
    index: _Index,
    answer: tuple[int, dict[str, str] | None],
    upload: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    index.answers = [answer]
    assert release.main(["index", VERSION, "--index", "pypi"]) == 0
    assert capsys.readouterr().out.splitlines() == [f"upload={upload}"]
    assert index.paths == [f"/pypi/spectrafit-core/{VERSION}/json"]


@pytest.mark.parametrize("complete", [True, False])
@pytest.mark.parametrize(
    "files",
    [
        {**_SUMS, "a.whl": "d" * 64},
        {"a.whl": "d" * 64},
        {**_SUMS, "d.whl": "d" * 64},
        {"d.whl": "d" * 64},
    ],
)
def test_another_file_on_the_index_is_red_at_once(
    index: _Index,
    files: dict[str, str],
    complete: bool,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The number is taken by another build. It is never changed to get past this."""
    index.answers = [(200, files)]
    options = ["--complete"] if complete else []
    assert release.main(["index", VERSION, "--index", "testpypi", *options]) == 1
    done = capsys.readouterr()
    assert done.out == ""
    assert "whl" in done.err
    assert len(index.paths) == 1


@pytest.mark.parametrize("answer", [(500, None), (403, None), (200, None)])
def test_an_index_that_does_not_answer_is_red(
    index: _Index,
    answer: tuple[int, dict[str, str] | None],
) -> None:
    index.answers = [answer]
    assert release.main(["index", VERSION, "--index", "pypi"]) == 1


def test_after_the_upload_it_waits_for_all_files(index: _Index) -> None:
    index.answers = [(404, None), (200, _some("a.whl")), (500, None), (200, _SUMS)]
    assert release.main(["index", VERSION, "--index", "pypi", "--complete"]) == 0
    assert len(index.paths) == 4


@pytest.mark.parametrize("answer", [(404, None), (200, _some("a.whl", "b.whl"))])
def test_after_the_upload_a_missing_file_is_red(
    index: _Index,
    answer: tuple[int, dict[str, str] | None],
    capsys: pytest.CaptureFixture[str],
) -> None:
    index.answers = [answer]
    options = ["--complete", "--attempts", "3"]
    assert release.main(["index", VERSION, "--index", "pypi", *options]) == 1
    assert len(index.paths) == 3
    assert "c.tar.gz" in capsys.readouterr().err


@pytest.mark.parametrize("sums", ["", "abc  a.whl", f"{'a' * 64}  ../a.whl"])
def test_without_the_checksums_of_the_build_it_is_red(
    index: _Index,
    sums: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index.answers = [(404, None)]
    monkeypatch.setenv("SUMS", sums)
    assert release.main(["index", VERSION, "--index", "pypi"]) == 1
    assert index.paths == []


@pytest.mark.parametrize("version", ["", "../x", "1.2.0a1/json?", "v1.2.0"])
def test_a_version_cannot_leave_the_address(index: _Index, version: str) -> None:
    index.answers = [(404, None)]
    assert release.main(["index", version, "--index", "pypi"]) == 1
    assert index.paths == []


def test_the_two_indexes_are_named_once() -> None:
    assert release.INDEXES == {"testpypi": "https://test.pypi.org", "pypi": "https://pypi.org"}


def test_the_comparison_over_every_state_of_three_files() -> None:
    """Every file absent, equal or changed on the index, with and without a foreign file."""
    from itertools import product

    names = list(_SUMS)
    states: list[Callable[[str], dict[str, str]]] = [
        lambda _name: {},
        lambda name: {name: _SUMS[name]},
        lambda name: {name: "f" * 64},
    ]
    for picks in product(range(3), repeat=3):
        for foreign in ({}, {"x.whl": "a" * 64}):
            found = dict(foreign)
            for name, pick in zip(names, picks, strict=True):
                found.update(states[pick](name))
            if foreign or 2 in picks:
                with pytest.raises(Refusal):
                    release.missing_files(found, _SUMS)
            else:
                absent = {n for n, pick in zip(names, picks, strict=True) if pick == 0}
                assert release.missing_files(found, _SUMS) == absent


# The files before PyPI


def _file(directory: Path, name: str, version: str) -> None:
    """A wheel or an sdist that has nothing but its metadata."""
    text = f"Metadata-Version: 2.4\nName: spectrafit-core\nVersion: {version}\n"
    if name.endswith(".whl"):
        with zipfile.ZipFile(directory / name, "w") as wheel:
            wheel.writestr(f"spectrafit_core-{version}.dist-info/METADATA", text)
        return
    with tarfile.open(directory / name, "w:gz") as sdist:
        info = tarfile.TarInfo(f"spectrafit_core-{version}/PKG-INFO")
        info.size = len(text)
        sdist.addfile(info, io.BytesIO(text.encode()))


@pytest.mark.parametrize("version", ["0.2.0", "0.2.0a1", "0.2.0a10", "0.2.0b1", "0.2.0rc1"])
def test_a_release_may_go_to_pypi(
    tmp_path: Path,
    version: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for name in ("a.whl", "b.whl", "c.tar.gz"):
        _file(tmp_path, name, version)
    assert release.main(["releasable", str(tmp_path)]) == 0
    assert version in capsys.readouterr().out


@pytest.mark.parametrize("place", ["a.whl", "c.tar.gz", "all"])
@pytest.mark.parametrize(
    "version",
    [
        "0.2.0a1.dev20261231235959",
        "0.2.0.dev20261231235959",
        "0.2.0.dev0",
        "0.2.0a1+local",
        "0.2.0.post1",
        "0.2.0-alpha.1",
        "0.2",
    ],
)
def test_no_other_version_may_go_to_pypi(tmp_path: Path, version: str, place: str) -> None:
    """The metadata counts, not the name of the file, and one such file is enough."""
    for name in ("a.whl", "c.tar.gz"):
        _file(tmp_path, name, version if place in {name, "all"} else "0.2.0a1")
    assert release.main(["releasable", str(tmp_path)]) == 1


def test_files_of_two_releases_or_none_are_refused(tmp_path: Path) -> None:
    assert release.main(["releasable", str(tmp_path)]) == 1
    _file(tmp_path, "a.whl", "0.2.0a1")
    _file(tmp_path, "c.tar.gz", "0.2.0a2")
    assert release.main(["releasable", str(tmp_path)]) == 1


# The tag


def _git(repo: Path, *args: str) -> str:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    command = ["git", *identity, "-c", "commit.gpgsign=false", *args]
    done = subprocess.run(command, cwd=repo, capture_output=True, text=True, check=True)
    return done.stdout.strip()


def _source(repo: Path, project: str, cargo: str) -> None:
    """The version files of this repository with other versions."""
    for name, version in (("pyproject.toml", project), ("Cargo.toml", cargo)):
        text = (ROOT / name).read_text(encoding="utf-8")
        text, found = re.subn(r'(?m)^version = ".*"$', f'version = "{version}"', text, count=1)
        assert found == 1
        (repo / name).write_text(text, encoding="utf-8")


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repository on ``main`` with the versions of the first alpha."""
    path = tmp_path / "repo"
    path.mkdir()
    _git(path, "init", "-q", "-b", "main")
    _source(path, "0.2.0-alpha.1", "0.2.0-alpha.1")
    _git(path, "add", ".")
    _git(path, "commit", "-q", "-m", "release")
    monkeypatch.chdir(path)
    return path


def _tag(tag: str, main: str = "main") -> int:
    return release.main(["tag", tag, "--main", main])


def test_the_first_alpha_is_accepted(repo: Path) -> None:
    assert _tag("v0.2.0a1") == 0


def test_a_tag_on_an_older_state_of_main_is_accepted(repo: Path) -> None:
    released = _git(repo, "rev-parse", "HEAD")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "later")
    _git(repo, "checkout", "-q", released)
    assert _tag("v0.2.0a1") == 0


def test_a_tag_that_is_not_on_main_is_refused(
    repo: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _git(repo, "checkout", "-q", "-b", "other")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "never merged")
    assert _tag("v0.2.0a1") == 1
    assert "not on" in capsys.readouterr().err


def test_without_the_branch_the_tag_is_refused(repo: Path) -> None:
    assert _tag("v0.2.0a1", "origin/main") == 1


@pytest.mark.parametrize(
    "tag",
    [
        "0.2.0a1",
        "v0.2.0-alpha.1",
        "v0.2.0a01",
        "v0.2.0a1.dev20261231235959",
        "v0.2.0a2",
        "v0.2.0",
        "v0.2.0b1",
        "",
    ],
)
def test_another_tag_is_refused(repo: Path, tag: str) -> None:
    assert _tag(tag) == 1


@pytest.mark.parametrize(
    ("project", "cargo", "tag", "good"),
    [
        ("0.2.0-alpha.1", "0.2.0-alpha.1", "v0.2.0a1", True),
        ("0.2.0a1", "0.2.0-alpha.1", "v0.2.0a1", True),
        ("0.2.0-beta.2", "0.2.0-beta.2", "v0.2.0b2", True),
        ("0.2.0-rc.1", "0.2.0-rc.1", "v0.2.0rc1", True),
        ("0.2.0", "0.2.0", "v0.2.0", True),
        ("0.1.3", "0.2.0-alpha.1", "v0.2.0a1", False),
        ("0.2.0-alpha.1", "0.1.3", "v0.2.0a1", False),
        ("0.2.0-alpha.2", "0.2.0-alpha.2", "v0.2.0a1", False),
        ("0.2.0-alpha", "0.2.0-alpha", "v0.2.0a1", False),
        ("0.2.0-dev.1", "0.2.0-dev.1", "v0.2.0a1", False),
    ],
)
def test_the_source_has_the_version_of_the_tag(
    repo: Path,
    project: str,
    cargo: str,
    tag: str,
    good: bool,
) -> None:
    _source(repo, project, cargo)
    assert (_tag(tag) == 0) is good


def test_a_source_without_a_version_is_refused(repo: Path) -> None:
    (repo / "Cargo.toml").write_text("[workspace]\n", encoding="utf-8")
    assert _tag("v0.2.0a1") == 1


# --- the commit of the mirror that gets the same tag ---------------------------


@pytest.fixture
def mirrored(repo: Path) -> Path:
    """The release is tagged on ``main``; ``github/main`` is another history with trailers."""
    _git(repo, "tag", "-a", "-m", "release", "v0.2.0a1")
    _git(repo, "checkout", "-q", "--orphan", "mirror")
    _git(repo, "commit", "-q", "-m", "start")
    _mirror(repo, "0" * 40)
    return repo


def _mirror(repo: Path, source: str, committer: str = release.SYNC_COMMITTER) -> str:
    """Add a commit that names ``source``, as the sync does, and return its hash."""
    _git(
        repo,
        "-c",
        f"committer.email={committer}",
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        f"sync\n\nGitLab-Commit: {source}",
    )
    _git(repo, "update-ref", "refs/remotes/github/main", "HEAD")
    return _git(repo, "rev-parse", "HEAD").strip()


def _find(tag: str = "v0.2.0a1", github: str = "github/main") -> int:
    return release.main(["mirror", tag, "--github", github])


@pytest.mark.parametrize("gap", ["\r", " ", "\rGitLab-Commit: "])
def test_an_address_that_holds_the_hash_names_no_commit(mirrored: Path, gap: str) -> None:
    source = _git(mirrored, "rev-parse", "refs/tags/v0.2.0a1^{commit}").strip()
    address = f"committer.email={release.SYNC_COMMITTER}{gap}{source}"
    _git(mirrored, "-c", address, "commit", "-q", "--allow-empty", "-m", "ordinary work")
    _git(mirrored, "update-ref", "refs/remotes/github/main", "HEAD")
    assert _find() == 1


def test_the_mirror_commit_of_the_tag_is_named(
    mirrored: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Only its hash goes to stdout, also when the mirror has moved on since."""
    sha = _mirror(mirrored, _git(mirrored, "rev-parse", "v0.2.0a1^{commit}").strip())
    _mirror(mirrored, "1" * 40)
    before = _git(mirrored, "for-each-ref")
    assert _find() == 0
    assert capsys.readouterr().out == f"{sha}\n"
    assert _git(mirrored, "for-each-ref") == before


@pytest.mark.parametrize("times", [0, 2])
def test_without_exactly_one_commit_nothing_is_named(
    mirrored: Path,
    times: int,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for _ in range(times):
        _mirror(mirrored, _git(mirrored, "rev-parse", "v0.2.0a1^{commit}").strip())
    assert _find() == 1
    assert capsys.readouterr().out == ""


def test_only_a_sync_on_the_first_parent_line_counts(
    mirrored: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Neither a quoted line of another committer, nor a commit that a merge brought along."""
    source = _git(mirrored, "rev-parse", "v0.2.0a1^{commit}").strip()
    _mirror(mirrored, source, "noreply@github.com")
    assert _find() == 1
    _git(mirrored, "checkout", "-q", "-b", "topic")
    _mirror(mirrored, source)
    _git(mirrored, "checkout", "-q", "mirror")
    _git(mirrored, "merge", "-q", "--no-ff", "-m", "merge topic", "topic")
    _git(mirrored, "update-ref", "refs/remotes/github/main", "HEAD")
    assert _find() == 1
    assert capsys.readouterr().out == ""
    sha = _mirror(mirrored, source)
    assert _find() == 0
    assert capsys.readouterr().out == f"{sha}\n"


def test_an_unknown_tag_or_branch_names_nothing(mirrored: Path) -> None:
    _mirror(mirrored, _git(mirrored, "rev-parse", "v0.2.0a1^{commit}").strip())
    assert _find("v0.2.0a2") == 1
    assert _find(github="github/other") == 1
    assert _find("main") == 1


def test_the_hold_stops_the_tag_for_the_mirror(
    mirrored: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _mirror(mirrored, _git(mirrored, "rev-parse", "v0.2.0a1^{commit}").strip())
    hold = mirrored / "PUBLISH_HOLD.md"  # publish-excluded-ok: made-up file in tmp_path
    hold.write_text("not yet\n", encoding="utf-8")
    assert _find() == 1
    done = capsys.readouterr()
    assert done.out == ""
    assert "PUBLISH_HOLD.md is present" in done.err


# --- the approval of the environment -------------------------------------------


@pytest.fixture
def environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[int, object], list[str]]]:
    """Start a server that answers for the environment; the result collects what was asked."""
    servers = []

    def start(status: int, answer: object) -> list[str]:
        asked: list[str] = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                asked.append(f"{self.path} {self.headers['Authorization']}")
                self.send_response(status)
                self.end_headers()
                self.wfile.write(json.dumps(answer).encode())

            def log_message(self, *_: object) -> None:
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        servers.append(server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        monkeypatch.setenv("GITHUB_API_URL", f"http://127.0.0.1:{server.server_address[1]}")
        monkeypatch.setenv("GITHUB_REPOSITORY", "owner/project")
        monkeypatch.setenv("GITHUB_TOKEN", "made-up")
        return asked

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


_REVIEWER = {"type": "User", "reviewer": {"login": "someone"}}


@pytest.mark.parametrize(
    ("status", "answer", "good"),
    [
        (200, [{"type": "required_reviewers", "reviewers": [_REVIEWER]}], True),
        (
            200,
            [{"type": "branch_policy"}, {"type": "required_reviewers", "reviewers": [_REVIEWER]}],
            True,
        ),
        (200, [{"type": "required_reviewers", "reviewers": []}], False),
        (200, [{"type": "required_reviewers"}], False),
        (200, [{"type": "wait_timer", "wait_timer": 30}, {"type": "branch_policy"}], False),
        (200, [{"type": "wait_timer", "reviewers": [_REVIEWER]}], False),
        (200, [], False),
        (200, None, False),
        (404, [], False),
        (403, [{"type": "required_reviewers", "reviewers": [_REVIEWER]}], False),
    ],
)
def test_an_environment_without_a_reviewer_is_refused(
    environment: Callable[[int, object], list[str]],
    status: int,
    answer: object,
    good: bool,
) -> None:
    asked = environment(status, {"name": "pypi", "protection_rules": answer})
    assert (release.main(["approval", "pypi"]) == 0) is good
    assert asked == ["/repos/owner/project/environments/pypi Bearer made-up"]


def test_an_answer_that_is_no_environment_is_refused(
    environment: Callable[[int, object], list[str]],
) -> None:
    environment(200, ["other"])
    assert release.main(["approval", "pypi"]) == 1


# --- the pipeline on GitLab ------------------------------------------------------

_COMMIT = "c" * 40
_BOT_ID = 334580965


def _status(
    state: str = "success",
    creator: int = _BOT_ID,
    name: str = "gitlab/full-pipeline",
) -> dict:
    return {"state": state, "context": name, "creator": {"id": creator}}


@pytest.mark.parametrize(
    ("status", "answer", "good"),
    [
        (200, [_status()], True),
        (200, [_status(name="other", state="failure"), _status(), _status("failure")], True),
        (200, [], False),
        (200, [_status(name="other")], False),
        (200, [_status("pending")], False),
        (200, [_status("failure"), _status()], False),
        (200, [_status(creator=1)], False),
        (200, [_status(creator=1), _status()], False),
        (200, [{**_status(), "creator": None}], False),
        (200, {"message": "other"}, False),
        (200, None, False),
        (403, [_status()], False),
        (404, [_status()], False),
    ],
)
def test_only_the_newest_status_from_the_sync_counts(
    environment: Callable[[int, object], list[str]],
    status: int,
    answer: object,
    good: bool,
) -> None:
    asked = environment(status, answer)
    assert (release.main(["pipeline", _COMMIT]) == 0) is good
    assert asked == [f"/repos/owner/project/commits/{_COMMIT}/statuses?per_page=100 Bearer made-up"]


@pytest.mark.parametrize("commit", ["", "main", "c" * 39, "c" * 41, "C" * 40, "../" + "c" * 40])
def test_only_a_full_hash_is_asked_for(
    environment: Callable[[int, object], list[str]],
    commit: str,
) -> None:
    asked = environment(200, [_status()])
    assert release.main(["pipeline", commit]) == 1
    assert not asked
