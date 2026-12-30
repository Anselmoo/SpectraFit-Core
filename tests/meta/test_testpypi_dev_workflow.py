"""The TestPyPI dev upload, its stamping script and the publish waits.

``testpypi-dev.yml`` must only ever upload ``X.Y.ZaN.dev<14 digits>`` wheels of the
mirrored GitLab commit to TestPyPI. It starts by itself on each new state of the public
``main``, or by hand. The script behind it,
``scripts/stamp_dev_version.py``, is run here against throwaway git repositories
and fake distributions; the GitLab wait loop runs against a stub ``python3``.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import tomllib
import zipfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/stamp_dev_version.py"
SHELL = ROOT / "scripts/dev_wheel_build.sh"
WORKFLOW = ROOT / ".github/workflows/testpypi-dev.yml"
BUILD = ROOT / ".github/workflows/build-wheels.yml"
SHA = "a" * 40
BOT = "334580965+spectrafit-core-sync[bot]@users.noreply.github.com"
EPOCH = 1_798_761_599  # 2026-12-31T23:59:59Z
INTERNAL = "0.2.0.dev20261231235959"
VERSION = "0.2.0a1.dev20261231235959"
URL = "https://github.com/Anselmoo/SpectraFit-Core/search?type=commits&q=" + SHA


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _jobs() -> dict:
    return _load(WORKFLOW)["jobs"]


def _run(*args: str, cwd: Path = ROOT, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=cwd,
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        check=False,
    )


def _repo(
    tmp_path: Path,
    message: str,
    *tags: str,
    series: str = "0.2.0a1",
    committer: str = BOT,
) -> Path:
    """A repository with one commit, release tags and the given next pre-release."""
    repo = tmp_path / "repo"
    repo.mkdir()
    text, found = re.subn(
        r'(?m)^next_prerelease = ".*"$',
        f'next_prerelease = "{series}"',
        (ROOT / "pyproject.toml").read_text(encoding="utf-8"),
    )
    assert found == 1
    (repo / "pyproject.toml").write_text(text, encoding="utf-8")
    env = {
        **os.environ,
        "GIT_COMMITTER_DATE": f"{EPOCH} +0900",
        "GIT_AUTHOR_DATE": f"{EPOCH} +0900",
        "GIT_COMMITTER_EMAIL": committer,
    }
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    for args in (
        ["init", "-q"],
        ["commit", "-q", "--allow-empty", "-m", message],
        *(["tag", "-a", "-m", tag, tag] for tag in tags or ["v0.1.3"]),
    ):
        subprocess.run([*git, *args], cwd=repo, env=env, check=True)
    return repo


def _sync_message(trailer: str) -> str:
    return f"sync: gitlab main\n\nAutomated sync.\n\n{trailer}"


# Base version and computation


def test_next_version_is_the_only_base_of_dev_versions() -> None:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    base = data["tool"]["spectrafit"]["next_version"]
    assert base == "0.2.0"
    files = [
        *ROOT.glob("scripts/*.sh"),
        *ROOT.glob("scripts/*.py"),
        *ROOT.glob(".github/workflows/*.yml"),
        *ROOT.glob(".gitlab/*.yml"),
        ROOT / ".gitlab-ci.yml",
    ]
    second = re.compile(
        rf"DEV_BASE_VERSION|BASE_VERSION=|next_version\s*=\s*[\"'0-9]|[0-9]+\.[0-9]+\.[0-9]+\.dev|(?<![\w.]){re.escape(base)}(?![\w.])",
    )
    hits = [
        f"{f.relative_to(ROOT)}: {m.group()}"
        for f in files
        for m in second.finditer(f.read_text(encoding="utf-8"))
    ]
    assert not hits, hits
    assert (ROOT / "pyproject.toml").read_text(encoding="utf-8").count("next_version") == 1


@pytest.mark.parametrize("zone", ["UTC", "Pacific/Kiritimati"])
def test_script_and_shell_build_compute_the_same_utc_version(tmp_path: Path, zone: str) -> None:
    repo = _repo(tmp_path, "init")
    mine = _run("version", cwd=repo, TZ=zone)
    shell = subprocess.run(
        ["bash", "-c", f'source "{SHELL}"; dev_version'],
        cwd=repo,
        env={**os.environ, "TZ": zone},
        capture_output=True,
        text=True,
        check=False,
    )
    assert mine.returncode == 0, mine.stderr
    assert shell.returncode == 0, shell.stderr
    assert mine.stdout.strip() == shell.stdout.strip() == INTERNAL


@pytest.mark.parametrize(
    ("version", "url"),
    [(VERSION, ""), ("", URL), (VERSION, URL)],
)
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_stamp(tmp_path: Path, version: str, url: str, newline: str) -> None:
    target = tmp_path / "pyproject.toml"
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    target.write_bytes(text.replace("\n", newline).encode())
    result = _run("stamp", "--pyproject", str(target), "--version", version, "--source-commit", url)
    assert result.returncode == 0, result.stderr
    project = tomllib.loads(target.read_text(encoding="utf-8"))["project"]
    assert project["version"] == (version or tomllib.loads(text)["project"]["version"])
    assert project["urls"].get("Source-Commit") == (url or None)


# Refusals of resolve and provenance


def _resolve(
    repo: Path,
    ref: str = "refs/heads/main",
    sha: str | None = SHA,
) -> subprocess.CompletedProcess[str]:
    """Resolve as a start by hand does, or with ``sha`` None as a push does."""
    how = ["--automatic"] if sha is None else ["--gitlab-sha", sha]
    return _run("resolve", "--ref", ref, *how, cwd=repo)


@pytest.mark.parametrize("sha", [SHA, None], ids=["by hand", "push"])
def test_resolve_accepts_the_sync_commit(tmp_path: Path, sha: str | None) -> None:
    result = _resolve(_repo(tmp_path, _sync_message(f"GitLab-Commit: {SHA}")), sha=sha)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "upload=true",
        f"version={VERSION}",
        f"core_sha={SHA}",
        f"source_commit={URL}",
    ]


@pytest.mark.parametrize(
    ("trailer", "ref", "sha"),
    [
        (f"GitLab-Commit: {SHA}", "refs/heads/dev", SHA),
        (f"GitLab-Commit: {SHA}", "refs/tags/v0.2.0", SHA),
        (f"GitLab-Commit: {SHA}", "refs/heads/main", "a" * 39),
        (f"GitLab-Commit: {SHA}", "refs/heads/main", "A" * 40),
        (f"GitLab-Commit: {SHA}", "refs/heads/main", "b" * 40),
        ("no trailer", "refs/heads/main", SHA),
        (f"GitLab-Commit: {SHA}\nGitLab-Commit: {'b' * 40}", "refs/heads/main", SHA),
    ],
)
def test_resolve_refuses(tmp_path: Path, trailer: str, ref: str, sha: str) -> None:
    result = _resolve(_repo(tmp_path, _sync_message(trailer)), ref, sha)
    assert result.returncode == 1
    assert result.stdout == ""


def test_a_push_without_the_trailer_ends_green_and_uploads_nothing(tmp_path: Path) -> None:
    result = _resolve(_repo(tmp_path, "fix: a pull request merged on GitHub"), sha=None)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["upload=false"]
    assert "nothing to upload" in result.stderr


@pytest.mark.parametrize(
    ("trailer", "ref"),
    [
        (f"GitLab-Commit: {SHA}", "refs/heads/dev"),
        ("no trailer", "refs/heads/dev"),
        (f"GitLab-Commit: {SHA}\nGitLab-Commit: {'b' * 40}", "refs/heads/main"),
        ("GitLab-Commit: abc", "refs/heads/main"),
    ],
)
def test_a_push_with_a_wrong_trailer_or_branch_is_red(
    tmp_path: Path,
    trailer: str,
    ref: str,
) -> None:
    """Only a commit without any trailer is ordinary work on GitHub; these are errors."""
    result = _resolve(_repo(tmp_path, _sync_message(trailer)), ref, None)
    assert result.returncode == 1
    assert result.stdout == ""


@pytest.mark.parametrize("gap", ["\r", " ", "\rGitLab-Commit: "])
def test_an_address_that_holds_the_hash_is_no_sync(tmp_path: Path, gap: str) -> None:
    """Git accepts such an address; the message of the commit has no trailer."""
    repo = _repo(tmp_path, "ordinary work", committer=f"{BOT}{gap}{SHA}")
    assert _run("provenance", "--optional", cwd=repo).stdout == "core_sha=\nsource_commit=\n"


def test_a_quoted_trailer_is_no_sync(tmp_path: Path) -> None:
    """The text of a merged pull request ends up in the commit, whose committer is GitHub then."""
    message = _sync_message(f"GitLab-Commit: {SHA}")
    repo = _repo(tmp_path, message, committer="noreply@github.com")
    push = _resolve(repo, sha=None)
    assert (push.returncode, push.stdout) == (0, "upload=false\n"), push.stderr
    assert _resolve(repo).returncode == 1
    assert _run("provenance", cwd=repo).returncode == 1
    assert _run("provenance", "--optional", cwd=repo).stdout == "core_sha=\nsource_commit=\n"


@pytest.mark.parametrize("command", ["resolve", "provenance"])
def test_a_public_package_names_no_other_server_as_its_source(tmp_path: Path, command: str) -> None:
    """No variable can change the address, and no workflow has one whose value its log would show."""
    repo = _repo(tmp_path, _sync_message(f"GitLab-Commit: {SHA}"))
    words = ["--ref", "refs/heads/main", "--automatic"] if command == "resolve" else []
    done = _run(command, *words, cwd=repo, SOURCE_COMMIT_URL_PREFIX="https://git.example/")
    assert done.returncode == 0, done.stderr
    assert "source_commit=https://github.com/" in done.stdout
    assert "git.example" not in done.stdout + done.stderr
    for workflow in (ROOT / ".github" / "workflows").glob("*.yml"):
        assert "vars." not in workflow.read_text(encoding="utf-8"), workflow.name


def test_the_internal_wheels_have_their_address_from_another_place() -> None:
    """``dev_wheel_build.sh`` stamps the address of GitLab, which the public commands refuse."""
    text = SHELL.read_text(encoding="utf-8")
    assert not re.search(r"stamp_dev_version\.py\S* (resolve|provenance)", text)


def test_both_directions_know_the_same_identity() -> None:
    sys.path.insert(0, str(SCRIPT.parent))
    import publish_sync  # ty: ignore[unresolved-import]
    import stamp_dev_version as stamp  # ty: ignore[unresolved-import]

    assert publish_sync._BOT_EMAIL == stamp.SYNC_COMMITTER == BOT


def test_resolve_needs_one_way_to_start(tmp_path: Path) -> None:
    repo = _repo(tmp_path, _sync_message(f"GitLab-Commit: {SHA}"))
    both = ("resolve", "--ref", "refs/heads/main", "--automatic", "--gitlab-sha", SHA)
    assert _run(*both, cwd=repo).returncode == 2
    assert _run("resolve", "--ref", "refs/heads/main", cwd=repo).returncode == 2


@pytest.mark.parametrize(
    ("series", "tags", "good"),
    [
        ("0.2.0a1", ["v0.1.3"], True),
        ("0.2.0a1", ["v0.1.3", "v0.1.9"], True),
        ("0.2.0a1", ["v0.1.3", "v0.2.0a1"], False),
        ("0.2.0a2", ["v0.1.3", "v0.2.0a1"], True),
        ("0.2.0a2", ["v0.2.0a1", "v0.2.0a2"], False),
        ("0.2.0a2", ["v0.2.0a1", "v0.2.0a3"], False),
        ("0.2.0a10", ["v0.2.0a9"], True),
        ("0.2.0a9", ["v0.2.0a10"], False),
        ("0.2.0a9", ["v0.2.0b1"], False),
        ("0.2.0b1", ["v0.2.0a9"], True),
        ("0.2.0rc1", ["v0.2.0b9"], True),
        ("0.2.0rc9", ["v0.2.0"], False),
        ("0.2.0a1", ["v0.10.0"], False),
        # A gap, or a number before the first one: a typing error would use up numbers for good.
        ("0.2.0a5", ["v0.1.3"], False),
        ("0.2.0a3", ["v0.1.3", "v0.2.0a1"], False),
        ("0.2.0a0", ["v0.1.3"], False),
        ("0.2.0b2", ["v0.2.0a9"], False),
        ("0.2.0rc1", ["v0.2.0a9"], True),
        ("0.2.0b3", ["v0.2.0a9", "v0.2.0b1", "v0.2.0b2"], True),
        # Without a release tag the clone cannot say what was released.
        ("0.2.0a1", ["other"], False),
        ("0.2.0a1", ["v0.2.0a1.dev20261231235959", "v0.2.0a1-github"], False),
    ],
)
def test_the_next_prerelease_is_the_one_after_the_last_release(
    tmp_path: Path,
    series: str,
    tags: list[str],
    good: bool,
) -> None:
    repo = _repo(tmp_path, _sync_message(f"GitLab-Commit: {SHA}"), *tags, series=series)
    result = _resolve(repo)
    assert result.returncode == (0 if good else 1), result.stderr
    if good:
        assert f"version={series}.dev20261231235959" in result.stdout.splitlines()
    else:
        assert result.stdout == ""
        assert "release" in result.stderr


@pytest.mark.parametrize("series", ["0.2.0", "0.2.1a1", "0.2.0-alpha.1", "0.2.0a", "0.2.0a01", ""])
def test_the_next_prerelease_has_one_form_and_the_series_of_the_wheels(
    tmp_path: Path,
    series: str,
) -> None:
    repo = _repo(tmp_path, _sync_message(f"GitLab-Commit: {SHA}"), series=series)
    result = _resolve(repo)
    assert result.returncode == 1
    assert "next_prerelease" in result.stderr


def test_the_order_of_the_versions_is_the_one_of_the_index() -> None:
    """The script has no ``packaging`` on a runner; here its order is compared with it."""
    from itertools import combinations

    from packaging.version import Version

    sys.path.insert(0, str(SCRIPT.parent))
    import stamp_dev_version as stamp  # ty: ignore[unresolved-import]

    texts = [
        f"{base}{suffix}"
        for base in ("0.1.9", "0.2.0", "0.10.0", "1.0.0")
        for suffix in ("a1", "a2", "a10", "b1", "rc1", "rc2", "")
    ]
    for left, right in combinations(texts, 2):
        ours = stamp.release_key(left) < stamp.release_key(right)
        assert ours is (Version(left) < Version(right)), (left, right)


def test_provenance_needs_the_trailer_unless_optional(tmp_path: Path) -> None:
    repo = _repo(tmp_path, "plain")
    assert _run("provenance", cwd=repo).returncode == 1
    optional = _run("provenance", "--optional", cwd=repo)
    assert optional.returncode == 0, optional.stderr
    assert optional.stdout.splitlines() == ["core_sha=", "source_commit="]


# Distribution checks

_NAMES = [
    f"spectrafit_core-{VERSION}-cp313-abi3-{platform}.whl"
    for platform in (
        "manylinux_2_28_x86_64",
        "manylinux_2_28_aarch64",
        "macosx_11_0_arm64",
        "macosx_10_12_x86_64",
        "win_amd64",
    )
]


def _dists(directory: Path, version: str = VERSION, url: str = URL) -> Path:
    directory.mkdir()
    meta = f"Name: spectrafit-core\nVersion: {version}\nProject-URL: Source-Commit, {url}\n"
    for name in _NAMES:
        with zipfile.ZipFile(directory / name, "w") as wheel:
            wheel.writestr(f"spectrafit_core-{version}.dist-info/METADATA", meta)
    with tarfile.open(directory / f"spectrafit_core-{VERSION}.tar.gz", "w:gz") as sdist:
        info = tarfile.TarInfo(f"spectrafit_core-{version}/PKG-INFO")
        info.size = len(meta)
        sdist.addfile(info, io.BytesIO(meta.encode()))
    return directory


def _check(directory: Path, version: str = VERSION) -> subprocess.CompletedProcess[str]:
    return _run("check-dist", str(directory), "--version", version, "--sha", SHA)


def test_check_dist_lists_every_sha256(tmp_path: Path) -> None:
    result = _check(_dists(tmp_path / "dist"))
    assert result.returncode == 0, result.stderr
    assert len(result.stdout.splitlines()) == 6


@pytest.mark.parametrize(
    "version",
    [
        "0.2.0",
        "0.2.0rc1",
        "0.2.0a1",
        # The internal wheels of develop have this form; it sorts before every alpha.
        INTERNAL,
        "0.2.0a1.dev1",
        "0.2.0a1.dev2026123123595",
        "0.2.0a1.dev202612312359590",
        VERSION + "+local",
        "0.2a1.dev20261231235959",
        "1!" + VERSION,
    ],
)
def test_version_guard_refuses_other_forms(tmp_path: Path, version: str) -> None:
    result = _check(_dists(tmp_path / "dist", version), version)
    assert result.returncode == 1
    assert "not a development version" in result.stderr


@pytest.mark.parametrize(
    "defect",
    ["version", "url", "missing", "extra", "nosdist"],
)
def test_check_dist_refuses(tmp_path: Path, defect: str) -> None:
    other = VERSION[:-1] + "8"
    directory = _dists(
        tmp_path / "dist",
        other if defect == "version" else VERSION,
        URL[:-1] + "b" if defect == "url" else URL,
    )
    match defect:
        case "missing":
            (directory / _NAMES[0]).unlink()
        case "extra":
            shutil.copy(directory / _NAMES[0], directory / _NAMES[0].replace("cp313", "cp312"))
        case "nosdist":
            next(directory.glob("*.tar.gz")).unlink()
    assert _check(directory).returncode == 1


def test_verify_sums_refuses_changed_unlisted_and_empty(tmp_path: Path) -> None:
    files = tmp_path / "files"
    files.mkdir()
    sums = tmp_path / "SHA256SUMS"
    sums.write_text(f"{'0' * 64}  a.whl\n", encoding="utf-8")
    assert _run("verify-sums", str(files), str(sums)).returncode == 1
    (files / "a.whl").write_bytes(b"x")
    assert _run("verify-sums", str(files), str(sums)).returncode == 1
    digest = "2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881"
    sums.write_text(f"{digest}  a.whl\n", encoding="utf-8")
    assert _run("verify-sums", str(files), str(sums)).returncode == 0
    (files / "b.whl").write_bytes(b"x")
    assert _run("verify-sums", str(files), str(sums)).returncode == 1


def _stamp(monkeypatch: pytest.MonkeyPatch, answer: Callable[[str], tuple[int, str]]) -> ModuleType:
    """The script as a module; ``answer`` gives exit code and output of each program it runs."""
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    import stamp_dev_version as stamp  # ty: ignore[unresolved-import]

    def run(command: list, **_: object) -> subprocess.CompletedProcess[str]:
        code, out = answer(command[-1]) if "-c" in command else (0, "")
        return subprocess.CompletedProcess(command, code, stdout=out, stderr="")

    monkeypatch.setattr(stamp.subprocess, "run", run)
    return stamp


@pytest.mark.parametrize("reported", [SHA, "b" * 40, ""], ids=["same", "other", "empty"])
def test_verify_binary_needs_the_compiled_sha(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    reported: str,
) -> None:
    stamp = _stamp(monkeypatch, lambda _: (0, f"{reported}\n"))
    if reported == SHA:
        assert stamp.verify_binary(tmp_path / "w.whl", SHA, "3.13") == SHA
    else:
        with pytest.raises(stamp.Refusal, match="differs from HEAD"):
            stamp.verify_binary(tmp_path / "w.whl", SHA, "3.13")


@pytest.mark.parametrize("crashing", ["sc.evaluate(", "sc.describe(", "check_fit()"])
def test_a_wheel_that_imports_but_crashes_is_refused(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    crashing: str,
) -> None:
    """The import and the SHA are fine; one call ends the process."""

    def answer(code: str) -> tuple[int, str]:
        return (-signal.SIGABRT if code.splitlines()[-1].count(crashing) else 0), SHA

    stamp = _stamp(monkeypatch, answer)
    with pytest.raises(stamp.Refusal, match="killed by SIGABRT"):
        stamp.verify_binary(tmp_path / "w.whl", SHA, "3.13")
    with pytest.raises(stamp.Refusal, match="killed by SIGABRT"):
        stamp.smoke(tmp_path / "w.whl", "3.13")


def test_smoke_refuses_a_call_that_hangs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    import stamp_dev_version as stamp  # ty: ignore[unresolved-import]

    monkeypatch.setattr(stamp, "_SMOKE_SECONDS", 0.2)
    with pytest.raises(stamp.Refusal, match="fit did not end within"):
        stamp._run_installed(Path(sys.executable), "import time; time.sleep(30)", "fit")


def test_the_smoke_calls_pass_on_the_built_extension() -> None:
    """The programs themselves, on the extension of this environment."""
    sys.path.insert(0, str(SCRIPT.parent))
    import stamp_dev_version as stamp  # ty: ignore[unresolved-import]

    for call in stamp._SMOKE_CALLS.values():
        stamp._run_installed(Path(sys.executable), stamp._SMOKE_SETUP + call, call)


@contextmanager
def _index(root: Path) -> Iterator[str]:
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        partial(SimpleHTTPRequestHandler, directory=str(root)),
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize(
    ("listed", "good"),
    [(["a.whl"], True), (["a.whl", "b.whl"], False), ([], False)],
)
def test_fetch_needs_the_same_files_and_digests(
    tmp_path: Path,
    listed: list[str],
    good: bool,
) -> None:
    sys.path.insert(0, str(SCRIPT.parent))
    import stamp_dev_version as stamp  # ty: ignore[unresolved-import]

    digest = "2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881"
    root = tmp_path / "index"
    (root / "pypi/spectrafit-core/1.0").mkdir(parents=True)
    (root / "a.whl").write_bytes(b"x")
    with _index(root) as base:
        (root / "pypi/spectrafit-core/1.0/json").write_text(
            json.dumps({"urls": [{"filename": "a.whl", "url": f"{base}/a.whl"}]}),
            encoding="utf-8",
        )
        sums = dict.fromkeys(listed, digest)
        if good:
            stamp.fetch("1.0", sums, tmp_path / "out", base)
            assert (tmp_path / "out/a.whl").read_bytes() == b"x"
        else:
            with pytest.raises(stamp.Refusal):
                stamp.fetch("1.0", sums, tmp_path / "out", base)


# Workflow shape


def test_it_starts_on_a_new_state_of_main_or_by_hand_with_a_required_sha() -> None:
    triggers = _load(WORKFLOW)[True]
    assert set(triggers) == {"push", "workflow_dispatch"}
    assert triggers["push"] == {"branches": ["main"]}
    assert triggers["workflow_dispatch"]["inputs"]["gitlab_sha"]["required"] is True


@pytest.mark.parametrize(
    ("event", "message", "sha", "code", "upload"),
    [
        ("push", _sync_message(f"GitLab-Commit: {SHA}"), "", 0, "true"),
        ("push", "fix: made on GitHub", "", 0, "false"),
        ("workflow_dispatch", _sync_message(f"GitLab-Commit: {SHA}"), SHA, 0, "true"),
        ("workflow_dispatch", _sync_message(f"GitLab-Commit: {SHA}"), "", 1, None),
        ("workflow_dispatch", "fix: made on GitHub", SHA, 1, None),
    ],
)
def test_the_resolve_step(
    tmp_path: Path,
    event: str,
    message: str,
    sha: str,
    code: int,
    upload: str | None,
) -> None:
    """The step itself, run as GitHub runs it."""
    repo = _repo(tmp_path, message)
    (repo / "scripts").symlink_to(SCRIPT.parent)
    output = tmp_path / "output"
    output.touch()
    checkout, step = _jobs()["resolve"]["steps"]
    assert checkout["with"] == {"fetch-depth": 0}, "the release tags are needed"
    assert step["env"]["EVENT"] == "${{ github.event_name }}"
    env = {"EVENT": event, "GIT_REF": "refs/heads/main", "GITLAB_SHA": sha}
    done = subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", step["run"]],
        cwd=repo,
        env={"PATH": os.environ["PATH"], "GITHUB_OUTPUT": str(output), **env},
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == code, done.stderr
    written = dict(line.split("=", 1) for line in output.read_text().splitlines())
    assert written.get("upload") == upload


def test_jobs_permissions_and_publish_shape() -> None:
    jobs = _jobs()
    assert list(jobs) == ["resolve", "build", "compare", "check", "index", "publish", "verify"]
    assert _load(WORKFLOW)["permissions"] == {"contents": "read"}
    assert [n for n, j in jobs.items() if "permissions" in j] == ["publish"]
    publish = jobs["publish"]
    assert publish["permissions"] == {"id-token": "write"}
    assert publish["environment"]["name"] == "testpypi-dev"
    assert publish["needs"] == ["build", "compare", "check", "index"]
    download, compare, upload = publish["steps"]
    assert download["uses"].startswith("actions/download-artifact@")
    assert set(compare) == {"name", "env", "run"}
    assert "scripts/" not in compare["run"], "nothing of the checkout runs with this right"
    assert upload["uses"].startswith("pypa/gh-action-pypi-publish@")
    assert upload["with"] == {
        "repository-url": "https://test.pypi.org/legacy/",
        "skip-existing": True,
    }


def test_without_the_trailer_no_other_job_runs_and_none_is_red() -> None:
    """GitHub skips every job that needs a skipped one, and a run of skipped jobs is green."""
    jobs = _jobs()
    assert {name: job["if"] for name, job in jobs.items() if "if" in job} == {
        "build": "needs.resolve.outputs.upload == 'true'",
    }
    assert jobs["build"]["needs"] == "resolve"
    for name in ("check", "index", "publish", "verify"):
        assert "build" in jobs[name]["needs"], name


def test_the_upload_step_is_skipped_when_the_index_has_the_same_files() -> None:
    """The step and not the job: a skipped job would take the verification with it."""
    *others, upload = _jobs()["publish"]["steps"]
    assert upload["if"] == "needs.index.outputs.upload == 'true'"
    assert not any("if" in step for step in others)
    script = "\n".join(step.get("run", "") for step in _jobs()["index"]["steps"])
    assert "release_check.py index" in script


def test_the_file_can_name_no_other_index() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    hosts = {h for h in re.findall(r"https?://([^/\s\"']+)", text) if "pypi" in h}
    assert hosts == {"test.pypi.org"}
    for word in ("twine", "uv publish", "UV_PUBLISH", "repository_url", "extra-index-url"):
        assert word not in text
    assert text.count("repository-url:") == 1
    assert text.count("gh-action-pypi-publish") == 1


def test_every_action_is_pinned_by_sha() -> None:
    for job in _jobs().values():
        for uses in [job.get("uses"), *[s.get("uses") for s in job.get("steps", [])]]:
            if uses and not uses.startswith("./"):
                assert re.search(r"@[0-9a-f]{40}$", uses), uses


def test_check_and_verify_cover_three_systems_and_two_pythons() -> None:
    for name in ("check", "verify"):
        matrix = _jobs()[name]["strategy"]["matrix"]
        assert set(matrix["os"]) == {"ubuntu-latest", "macos-latest", "windows-latest"}
        assert set(matrix["python-version"]) == {"3.13", "3.14"}
    check = "\n".join(s.get("run", "") for s in _jobs()["check"]["steps"])
    assert "check-dist" in check
    assert "verify-sums dist" in check
    assert "verify-binary" in check
    assert "GITHUB_STEP_SUMMARY" in check
    verify = "\n".join(s.get("run", "") for s in _jobs()["verify"]["steps"])
    assert "--no-deps" in verify
    assert "verify-sums" in verify
    assert "r_squared > 0.99" in verify


# GitLab: mirror job and the wait for GitHub checks


def _gitlab(name: str) -> dict:
    loader = type("L", (yaml.SafeLoader,), {})
    loader.add_constructor("!reference", lambda _l, _n: None)
    return yaml.load((ROOT / ".gitlab" / name).read_text(encoding="utf-8"), Loader=loader)


def test_mirror_job_is_manual_and_uses_the_job_token() -> None:
    jobs = _gitlab("72-rc-wheel.yml")
    job = jobs["testpypi:mirror"]
    assert job["extends"] == ".rc_wheel"
    assert jobs[".rc_wheel"]["when"] == "manual"
    assert not any("when" in r and r["when"] != "never" for r in jobs[".rc_wheel"]["rules"])
    assert "rules" not in job
    assert "when" not in job
    script = "\n".join(job["script"])
    assert script.index("fetch") < script.index("smoke") < script.index("uv publish")
    assert "CI_JOB_TOKEN" in script


def _seconds(text: str) -> int:
    return sum(int(n) * {"h": 3600, "m": 60}[u] for n, u in re.findall(r"(\d+)([hm])", text))


def _wait_loop(script: list[str]) -> int:
    """The place of the loop that waits for the checks on GitHub."""
    (place,) = [i for i, entry in enumerate(script) if "for wait_round in" in entry]
    return place


@pytest.mark.parametrize("job", ["publish:github", "publish:github:fast"])
def test_the_wait_fits_ci_token_and_job(job: str) -> None:
    spec = _gitlab("70-publish.yml")[job]
    loop = spec["script"][_wait_loop(spec["script"])]
    rounds = len(re.search(r"for wait_round in ([0-9 ]+);", loop)[1].split())
    each = int(re.search(r"--check-timeout (\d+)", loop)[1])
    assert each < 3600  # a GitHub App token lives one hour
    assert rounds * each >= 96 * 60
    assert rounds * each + 900 <= _seconds(spec["timeout"]) <= 3 * 3600


@pytest.mark.parametrize(
    ("pending", "status", "rounds"),
    [(0, 0, 1), (1, 0, 2), (9, 0, 3), (0, 1, 1)],
)
def test_wait_loop(tmp_path: Path, pending: int, status: int, rounds: int) -> None:
    script = _gitlab("70-publish.yml")["publish:github"]["script"]
    place = _wait_loop(script)
    renew, loop = script[place - 1], script[place]
    stub = tmp_path / "python3"
    stub.write_text(
        "#!/bin/sh\n"
        'case "$*" in\n'
        "*github_app_token*) echo mint >> mints; echo tok;;\n"
        "*) echo run >> runs\n"
        f'   [ "$(wc -l < runs)" -le {pending} ] && echo "required checks still pending"\n'
        f"   exit {status};;\n"
        "esac\n",
        encoding="utf-8",
    )
    stub.chmod(0o755)
    result = subprocess.run(
        ["bash", "-eo", "pipefail", "-c", f"{renew}\n{loop}"],
        cwd=tmp_path,
        env={**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == status, result.stderr
    assert len((tmp_path / "runs").read_text().split()) == rounds
    mints = tmp_path / "mints"
    assert (len(mints.read_text().split()) if mints.exists() else 0) == rounds - 1
