"""The CI dev-wheel jobs and scripts/dev_wheel_build.sh.

``dev-wheel:build`` runs the script with DEV_WHEEL_DOCKER=none inside its own
``image:``, so a digest bump in one place and not the other would build the CI
wheel with a different toolchain than a local run. That image has glibc 2.17 and
cannot install the manylinux_2_28 wheel, so ``dev-wheel:publish`` imports the
binary from the build job's artifact in a second digest-pinned image and is the
only job that uploads. Its ``before_script`` prints that image and refuses one
without a digest. The script's ``--upload`` skip path may only skip a version whose
published wheel carries ``Source-Commit`` for HEAD; the skip tests serve a fake
registry over local HTTP and source the script's functions.
"""

from __future__ import annotations

import contextlib
import functools
import http.server
import os
import re
import shutil
import subprocess
import threading
import tomllib
import zipfile
from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


SCRIPT = ROOT / "scripts/dev_wheel_build.sh"


def _jobs() -> dict:
    return yaml.safe_load((ROOT / ".gitlab/72-rc-wheel.yml").read_text(encoding="utf-8"))


def _script_image() -> str:
    match = re.search(r"^IMAGE=(\S+)$", SCRIPT.read_text(encoding="utf-8"), re.MULTILINE)
    assert match, "scripts/dev_wheel_build.sh has no IMAGE= line"
    return match.group(1)


def test_job_image_equals_script_image() -> None:
    assert _jobs()["dev-wheel:build"]["image"]["name"] == _script_image()


def test_both_ways_to_build_use_the_pinned_rustc() -> None:
    """rustc 1.98.0 can leave the methods of a trait object undefined; it must not build a wheel."""
    script = SCRIPT.read_text(encoding="utf-8")
    version = re.search(r"^RUST_VERSION=(\d+)\.(\d+)\.(\d+)$", script, re.MULTILINE)
    assert version, "scripts/dev_wheel_build.sh has no RUST_VERSION= line"
    assert version.groups() != ("1", "98", "0")
    assert script.count("maturin build --release") == 1
    build = _run('echo "$BUILD_SCRIPT"').stdout
    assert build.index('install "$RUSTUP_TOOLCHAIN"') < build.index("maturin build --release")
    assert build in _run('echo "$CONTAINER_SCRIPT"').stdout
    assert '-e RUSTUP_TOOLCHAIN="$RUST_VERSION"' in script
    assert "RUSTUP_TOOLCHAIN=$RUST_VERSION PYTHON_BIN" in script


def test_image_carries_the_maturin_of_the_lock_file() -> None:
    """The tag names the version; the build itself compares ``maturin --version``."""
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    (locked,) = [p["version"] for p in lock["package"] if p["name"] == "maturin"]
    assert _script_image().startswith(f"ghcr.io/pyo3/maturin:v{locked}@sha256:")
    build = _run('echo "$BUILD_SCRIPT"').stdout
    assert build.index('"$MATURIN_VERSION" ]]') < build.index("maturin build --release")
    assert _run("locked_maturin").stdout.strip() == locked


def test_container_build_does_not_share_the_output_of_the_host() -> None:
    """With the same rustc on both, cargo would run build scripts linked to the host's glibc."""
    assert "-e CARGO_TARGET_DIR=/work/target/manylinux " in SCRIPT.read_text(encoding="utf-8")


def test_upload_only_on_develop_push() -> None:
    job = _jobs()["dev-wheel:publish"]
    assert job["variables"]["DEV_WHEEL_UPLOAD"] == "true"
    rules = job["rules"]
    assert rules[0] == {"if": '$CI_IMAGE_REBUILD == "true"', "when": "never"}
    assert rules[1] == {"if": '$CREDENTIAL_CHECK == "true"', "when": "never"}
    assert rules[2] == {"if": '$MUTATION_TESTS == "true"', "when": "never"}
    assert rules[3] == {"if": '$BACKPORT_GITHUB == "true"', "when": "never"}
    assert rules[4] == {"if": '$CI_COMMIT_BRANCH == "develop" && $CI_PIPELINE_SOURCE == "push"'}
    for rule in rules[5:]:
        assert rule["when"] == "manual"
        assert rule["variables"]["DEV_WHEEL_UPLOAD"] == "false"


def test_build_job_never_uploads() -> None:
    job = _jobs()["dev-wheel:build"]
    script = "\n".join(job["script"])
    assert "--build-only" in script
    assert "--upload" not in script
    assert "DEV_WHEEL_PUBLISH_URL" not in job["variables"]
    assert job["variables"].get("DEV_WHEEL_UPLOAD") != "true"
    assert job["rules"] == _jobs()["dev-wheel:publish"]["rules"]


def test_publish_job_verifies_artifact_outside_build_image() -> None:
    jobs = _jobs()
    job = jobs["dev-wheel:publish"]
    assert job["needs"] == [
        {"job": "dev-wheel:build", "artifacts": True},
        {"job": "test:python:pytest", "artifacts": False, "optional": True},
    ]
    assert "--from-artifact" in "\n".join(job["script"])
    assert "target/dev-wheel/" in jobs["dev-wheel:build"]["artifacts"]["paths"]


PINNED = re.compile(r"[^\s@$]+@sha256:[0-9a-f]{64}")


def test_publish_image_is_pinned_by_digest() -> None:
    """A tag, or a missing ``image:`` (the mutable default), fails here."""
    image = _jobs()["dev-wheel:publish"].get("image")
    name = image["name"] if isinstance(image, dict) else image
    assert name, "dev-wheel:publish would run in the mutable default image"
    assert PINNED.fullmatch(name), f"not pinned by digest: {name}"
    assert name != _script_image(), "the build image (glibc 2.17) cannot install the wheel"


def _before_script(tmp_path: Path, image: str, tools: tuple[str, ...]) -> tuple[int, str]:
    """Run the publish job's before_script with only stub ``tools`` and grep on PATH."""
    stubs = tmp_path / "bin"
    stubs.mkdir()
    for tool in tools:
        (stubs / tool).write_text(f"#!/bin/sh\necho stub-{tool}\n", encoding="utf-8")
        (stubs / tool).chmod(0o755)
    grep = shutil.which("grep")
    bash = shutil.which("bash")
    assert grep
    assert bash
    (stubs / "grep").symlink_to(grep)
    result = subprocess.run(
        [bash, "-c", "\n".join(_jobs()["dev-wheel:publish"]["before_script"])],
        env={"PATH": str(stubs), "CI_JOB_IMAGE": image},
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode, result.stdout


TOOLS = ("uv", "python3", "git", "curl")
DIGEST_IMAGE = "registry.example/uv:1@sha256:" + "a" * 64


def test_publish_log_records_the_verification_image(tmp_path: Path) -> None:
    code, out = _before_script(tmp_path, DIGEST_IMAGE, TOOLS)
    assert code == 0, out
    assert f"verification image: {DIGEST_IMAGE}" in out.splitlines()


@pytest.mark.parametrize("image", ["", "registry.example/ci:latest", DIGEST_IMAGE[:-1]])
def test_publish_refuses_an_image_without_digest(tmp_path: Path, image: str) -> None:
    code, out = _before_script(tmp_path, image, TOOLS)
    assert code == 1
    assert "not pinned by digest" in out


@pytest.mark.parametrize("missing", TOOLS)
def test_publish_refuses_an_image_without_a_tool(tmp_path: Path, missing: str) -> None:
    present = tuple(tool for tool in TOOLS if tool != missing)
    code, out = _before_script(tmp_path, DIGEST_IMAGE, present)
    assert code == 1
    assert f"'{missing}' missing" in out


def _run(
    snippet: str,
    *args: str,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Source the script and run ``snippet`` in bash with positional ``args``."""
    return subprocess.run(
        ["bash", "-c", f'source "{SCRIPT}"; {snippet}', "check", *args],
        env={"PATH": os.environ["PATH"], **(env or {})},
        capture_output=True,
        text=True,
        check=False,
    )


def test_build_only_refuses_upload() -> None:
    result = _run("parse_args --build-only --upload")
    assert result.returncode == 1
    assert "--build-only cannot upload" in result.stderr


def test_publish_phase_never_uploads_an_unverified_binary(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    _fake_wheel(out / WHEEL, f"Version: {VERSION}\nProject-URL: Source-Commit, {SOURCE_URL}\n")
    snippet = (
        f'OUT_DIR="{out}"; UPLOAD=1; '
        'verify_binary() { die "binary core_sha differs"; }; '
        'upload() { echo "UPLOADED"; }; '
        'publish_wheel "$1" "$2" "$3"'
    )
    result = _run(snippet, VERSION, SOURCE_URL, "a" * 40)
    assert result.returncode == 1
    assert "binary core_sha differs" in result.stderr
    assert "UPLOADED" not in result.stdout


def test_publish_phase_uploads_after_verification(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    _fake_wheel(out / WHEEL, f"Version: {VERSION}\nProject-URL: Source-Commit, {SOURCE_URL}\n")
    snippet = (
        f'OUT_DIR="{out}"; UPLOAD=1; '
        'verify_binary() { echo "core_sha: $2"; }; '
        'upload() { echo "UPLOADED"; }; '
        'publish_wheel "$1" "$2" "$3"'
    )
    result = _run(snippet, VERSION, SOURCE_URL, "a" * 40)
    assert result.returncode == 0, result.stderr
    assert result.stdout.index("core_sha: ") < result.stdout.index("UPLOADED")


def test_publish_phase_needs_exactly_one_wheel(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    result = _run(f'OUT_DIR="{out}"; publish_wheel "$1" "$2" "$3"', VERSION, SOURCE_URL, "a" * 40)
    assert result.returncode == 1
    assert "expected exactly one wheel" in result.stderr


VERSION = "0.1.4.dev20261211120000"
SOURCE_URL = "https://gitlab.example/grp/core/-/commit/" + "a" * 40
WHEEL = f"spectrafit_core-{VERSION}-cp313-abi3-manylinux_2_28_x86_64.whl"


def _fake_wheel(path: Path, metadata: str) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"spectrafit_core-{VERSION}.dist-info/METADATA", metadata)


@contextlib.contextmanager
def _registry(root: Path) -> Iterator[str]:
    """Serve ``root`` over HTTP on a free local port and yield its base URL."""
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(root))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def _skip_check(tmp_path: Path, metadata: str | None) -> subprocess.CompletedProcess[str]:
    """Run the --upload skip path (already_published, then published_matches).

    ``metadata`` None lists the wheel in the index without serving the file.
    """
    index = tmp_path / "simple" / "spectrafit-core"
    files = tmp_path / "files"
    index.mkdir(parents=True)
    files.mkdir()
    if metadata is not None:
        _fake_wheel(files / WHEEL, metadata)
    (index / "index.html").write_text(
        f'<a href="../../files/{WHEEL}#sha256=00">{WHEEL}</a>\n',
        encoding="utf-8",
    )
    script = SCRIPT
    snippet = (
        f'source "{script}"; '
        f'already_published "$1" || {{ echo "not listed"; exit 3; }}; '
        'published_matches "$1" "$2" || die "published wheel $1 lacks Source-Commit $2"; '
        'echo "skip: ok"'
    )
    with _registry(tmp_path) as base:
        env = {
            "PATH": os.environ["PATH"],
            "DEV_WHEEL_PUBLISH_URL": base,
            "UV_PUBLISH_USERNAME": "user",
            "UV_PUBLISH_PASSWORD": "secret",
        }
        return subprocess.run(
            ["bash", "-c", snippet, "check", VERSION, SOURCE_URL],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )


def test_skip_needs_source_commit_of_head(tmp_path: Path) -> None:
    good = f"Version: {VERSION}\nProject-URL: Source-Commit, {SOURCE_URL}\n"
    result = _skip_check(tmp_path, good)
    assert result.returncode == 0, result.stderr
    assert "skip: ok" in result.stdout


def test_skip_refuses_published_wheel_without_source_commit(tmp_path: Path) -> None:
    result = _skip_check(tmp_path, f"Version: {VERSION}\n")
    assert result.returncode == 1
    assert f"published wheel {VERSION} lacks Source-Commit {SOURCE_URL}" in result.stderr


def test_skip_refuses_source_commit_of_another_commit(tmp_path: Path) -> None:
    other = SOURCE_URL.replace("a" * 40, "b" * 40)
    result = _skip_check(tmp_path, f"Version: {VERSION}\nProject-URL: Source-Commit, {other}\n")
    assert result.returncode == 1
    assert "lacks Source-Commit" in result.stderr


def test_skip_fails_when_listed_wheel_cannot_be_downloaded(tmp_path: Path) -> None:
    result = _skip_check(tmp_path, None)
    assert result.returncode == 1
    assert "cannot download the published wheel" in result.stderr


def test_publish_phase_skips_a_published_version_without_a_wheel(tmp_path: Path) -> None:
    """A build job that skipped leaves no wheel; the publish phase must skip too."""
    repo = tmp_path / "repo"
    repo.mkdir()
    git = [
        "git",
        "-C",
        str(repo),
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@t",
        "-c",
        "commit.gpgsign=false",
    ]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "init"], check=True)
    served = tmp_path / "registry"
    index = served / "simple" / "spectrafit-core"
    files = served / "files"
    index.mkdir(parents=True)
    files.mkdir()
    _fake_wheel(files / WHEEL, f"Version: {VERSION}\nProject-URL: Source-Commit, {SOURCE_URL}\n")
    (index / "index.html").write_text(
        f'<a href="../../files/{WHEEL}">{WHEEL}</a>\n',
        encoding="utf-8",
    )
    snippet = (
        f'cd "{repo}"; '
        "require_safe_out_dir() { OUT_DIR=empty-out; }; "
        f'dev_version() {{ echo "{VERSION}"; }}; '
        f'commit_url() {{ echo "{SOURCE_URL}"; }}; '
        'upload() { echo "UPLOADED"; }; '
        "main --from-artifact --upload"
    )
    with _registry(served) as base:
        result = _run(
            snippet,
            env={
                "DEV_WHEEL_PUBLISH_URL": base,
                "UV_PUBLISH_USERNAME": "user",
                "UV_PUBLISH_PASSWORD": "secret",
            },
        )
    assert result.returncode == 0, result.stderr
    assert "skip: the manylinux_2_28 cp313-abi3 wheel" in result.stdout
    assert "UPLOADED" not in result.stdout
