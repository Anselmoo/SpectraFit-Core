#!/usr/bin/env python3
r"""Version and provenance stamping for wheels, and the checks that read them back.

The single implementation behind ``scripts/dev_wheel_build.sh``, the GitHub
workflows ``build-wheels.yml``, ``release.yml`` and ``testpypi-dev.yml`` and the
GitLab job ``testpypi:mirror``. Standard library only, so it runs on a bare
runner on Linux, macOS and Windows.

There are two kinds of development versions. Both end in ``.dev<YYYYMMDDHHMMSS>``, the
committer time of ``HEAD`` in UTC, and take their base from ``[tool.spectrafit]`` in
``pyproject.toml``:

* the wheels of ``develop`` in the registry of the primary repository: ``next_version``, then ``.dev``
  (command ``version``);
* the public uploads to TestPyPI: ``next_prerelease``, as in ``1.2.0a1.dev...`` (command
  ``resolve``). It is always the pre-release that comes NEXT. An index sorts ``1.2.0a1.dev...``
  before ``1.2.0a1``, so after the release of ``1.2.0a1`` the base has to be ``1.2.0a2``.
  ``resolve`` reads the release tags and refuses a base that is not later than all of them.

The public sync commit keeps the commit date of the GitLab commit it mirrors, so the digits are the
same on both sides.

``Source-Commit`` is written under ``[project.urls]``. The public workflows do
not know where the GitLab repository lives: they write a search of the public
mirror for the GitLab SHA, taken from the ``GitLab-Commit`` trailer of ``HEAD``.

Subcommands: ``version``, ``stamp``, ``check-metadata``, ``resolve``,
``provenance``, ``check-dist``, ``smoke``, ``verify-binary``, ``verify-sums`` and
``fetch``. ``smoke`` runs a finished wheel in a clean environment, and
``verify-binary`` does the same before it compares the compiled SHA. Exit codes: 0 success, 1 a check refused, 2 wrong usage.
"""

from __future__ import annotations

import argparse
import contextlib
import email.parser
import hashlib
import json
import os
import platform
import re
import signal
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import urllib.request
import zipfile
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

NAME = "spectrafit-core"
_RELEASE = re.compile(r"([0-9]+)\.([0-9]+)\.([0-9]+)(?:(a|b|rc)(0|[1-9][0-9]*))?")
_DEV_VERSION = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+(?:a|b|rc)(?:0|[1-9][0-9]*)\.dev[0-9]{14}")
_BASE_VERSION = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+")
VERSION_TEXT = re.compile(r"[0-9][0-9A-Za-z.+]*")
_SHA = re.compile(r"[0-9a-f]{40}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_DEFAULT_URL_PREFIX = "https://github.com/Anselmoo/SpectraFit-Core/search?type=commits&q="
_TESTPYPI = "https://test.pypi.org"
SYNC_COMMITTER = "334580965+spectrafit-core-sync[bot]@users.noreply.github.com"
"""The e-mail address of the committer of every sync from GitLab."""
# Every wheel is built for the stable ABI of CPython 3.13, one per platform.
_ABI = "cp313-abi3"
# The platform tag of the wheel, keyed by ``sys.platform`` and ``platform.machine()``.
_PLATFORMS = {
    ("linux", "x86_64"): r"manylinux[^-]*_x86_64[^-]*",
    ("linux", "aarch64"): r"manylinux[^-]*_aarch64[^-]*",
    ("darwin", "arm64"): r"macosx[^-]*_arm64",
    ("darwin", "x86_64"): r"macosx[^-]*_x86_64",
    ("win32", "AMD64"): r"win_amd64",
}

# What `smoke` runs on an installed wheel, each call in a process of its own: a
# compiler fault can end the process, and `capabilities()` alone does not show it.
_SMOKE_SETUP = """
import numpy as np
import spectrafit_core as sc
x = np.linspace(-5.0, 5.0, 41)
y = 3.0 * np.exp(-0.5 * ((x - 0.5) / 1.2) ** 2)
truth = {"p.amplitude": 3.0, "p.center": 0.5, "p.sigma": 1.2}
graph = sc.compose([sc.gaussian("p", amplitude=2.0, center=0.2, sigma=1.0)]).build()
data = sc.MeasurementData(x=x.tolist(), y=y.tolist())
def check_fit(**options):
    result = sc.fit(graph, data, sc.FitOptions(**options))
    assert result.success, result.message
    for name, value in truth.items():
        assert abs(result.parameters[name].value - value) < 1e-6, (name, result.parameters[name])
"""
_SMOKE_CALLS = {
    "evaluate": "assert np.allclose(sc.evaluate(graph, truth, data), y, rtol=0, atol=1e-12)",
    "describe": (
        "d = sc.describe(graph, [x.size]); "
        "assert (d.problems, d.free_order, d.n_points, d.dof) == ((), tuple(truth), 41, 38), d"
    ),
    "fit": "check_fit()",
    "fit with trf": 'check_fit(solver="trf")',
    "fit with varpro": 'check_fit(solver="varpro")',
}
_SMOKE_SECONDS = 120


class Refusal(Exception):
    """A check refused; the message says which and why."""


def base_version(pyproject: Path) -> str:
    """Read the base of development versions.

    Args:
        pyproject: The project file.

    Returns:
        ``[tool.spectrafit] next_version``.

    Raises:
        Refusal: If the key is missing or is not ``X.Y.Z``.
    """
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    base = data.get("tool", {}).get("spectrafit", {}).get("next_version")
    if not isinstance(base, str) or not _BASE_VERSION.fullmatch(base):
        msg = f"{pyproject} needs [tool.spectrafit] next_version = X.Y.Z, found {base!r}"
        raise Refusal(msg)
    return base


def release_key(version: str) -> tuple[int, int, int, str, int] | None:
    """Return a key that sorts releases as an index does, or None for any other text.

    Args:
        version: ``X.Y.Z`` or ``X.Y.Z`` with ``aN``, ``bN`` or ``rcN``. ``a``, ``b`` and ``rc`` sort
            by their letters, and a final version after them.

    Returns:
        The key. A development version, a local one and every other spelling have none.
    """
    match = _RELEASE.fullmatch(version)
    if match is None:
        return None
    major, minor, patch, phase, number = match.groups()
    return int(major), int(minor), int(patch), phase or "z", int(number or 0)


def prerelease_base(pyproject: Path) -> str:
    """Read the base of the public development versions.

    Args:
        pyproject: The project file.

    Returns:
        ``[tool.spectrafit] next_prerelease``.

    Raises:
        Refusal: If the key is missing, is not a pre-release or belongs to another ``X.Y.Z`` than
            ``next_version``.
    """
    series = base_version(pyproject)
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    base = data["tool"]["spectrafit"].get("next_prerelease")
    match = _RELEASE.fullmatch(base) if isinstance(base, str) else None
    if match is None or match[4] is None or base != f"{series}{match[4]}{match[5]}":
        msg = (
            f"{pyproject} needs [tool.spectrafit] next_prerelease = {series} with aN, bN or rcN, "
            f"found {base!r}"
        )
        raise Refusal(msg)
    return base


def require_next(base: str, tags: list[str]) -> None:
    """Refuse a base that is not the next pre-release.

    It has to be later than every release, and the number has no gap: ``a1`` is the first alpha of a
    version and ``a2`` the one after it. The same holds for ``b`` and ``rc``. A phase may be left out.

    Args:
        base: The next pre-release.
        tags: The tags of the repository; those that are not ``v`` and a release are ignored.

    Raises:
        Refusal: If a release is equal or later, if the number is not the next one, or if there is no release tag at all, because the
            clone was made without them then.
    """
    keys = {tag: release_key(tag.removeprefix("v")) for tag in tags if tag.startswith("v")}
    released = {tag: key for tag, key in keys.items() if key is not None}
    if not released:
        msg = "this clone has no release tag, so the check cannot tell what was released"
        raise Refusal(msg)
    last = max(released, key=lambda tag: released[tag])
    key = release_key(base)
    if key is None or key <= released[last]:
        msg = (
            f"next_prerelease is {base}, but {last} is released already. An index would sort the new "
            "files before that release. Set next_prerelease in pyproject.toml to the one after it"
        )
        raise Refusal(msg)
    number = 1 + max((k[4] for k in released.values() if k[:4] == key[:4]), default=0)
    if key[4] != number:
        phase = base[: -len(str(key[4]))]
        msg = f"next_prerelease is {base}, but the next one of its kind is {phase}{number}"
        raise Refusal(msg)


def dev_version(base: str, epoch: int) -> str:
    """Return the development version of a commit time.

    Args:
        base: The version that comes next.
        epoch: Committer time in seconds since 1970.

    Returns:
        ``<base>.dev<YYYYMMDDHHMMSS>`` in UTC.
    """
    return f"{base}.dev{datetime.fromtimestamp(epoch, tz=UTC):%Y%m%d%H%M%S}"


def require_dev_version(version: str) -> None:
    """Refuse anything that is not a public development version.

    That is ``X.Y.Z``, then ``aN``, ``bN`` or ``rcN``, then ``.dev`` and 14 digits.

    Args:
        version: The version to test.

    Raises:
        Refusal: If it has another form.
    """
    if not _DEV_VERSION.fullmatch(version):
        msg = f"not a development version X.Y.ZaN.dev<14 digits>: {version!r}"
        raise Refusal(msg)


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def head_version(base: str) -> str:
    """Return the development version of ``HEAD`` in the current repository."""
    return dev_version(base, int(_git("log", "-1", "--format=%ct", "HEAD")))


def head_trailer() -> str | None:
    """Return the single ``GitLab-Commit`` trailer of ``HEAD``, or None if ``HEAD`` is no sync.

    The text of a pull request ends up in its commit, so the trailer of any other committer than the
    sync is a quotation. Whoever may push to the mirror can still write that name into a commit.

    Raises:
        Refusal: If there are several, or the value is not a 40-hex SHA.
    """
    # An address can hold a blank or a carriage return, but no NUL.
    shape = "--format=%ce%x00%(trailers:key=GitLab-Commit,valueonly)"
    committer, _, trailers = _git("log", "-1", shape, "HEAD").partition("\0")
    values = trailers.split()
    if not values or committer != SYNC_COMMITTER:
        return None
    if len(values) != 1 or not _SHA.fullmatch(values[0]):
        msg = f"HEAD needs exactly one 'GitLab-Commit: <40 hex>' trailer, found {values}"
        raise Refusal(msg)
    return values[0]


def source_commit_url(sha: str) -> str:
    """Return the public ``Source-Commit`` URL, which ends in ``sha``.

    It is fixed and no setting: the address stands in a public package, and a workflow prints the
    variables of a step in its log.
    """
    return _DEFAULT_URL_PREFIX + sha


def stamped_project(text: str, version: str | None, url: str | None, name: str) -> str:
    """Set ``[project].version`` and add ``Source-Commit``, then prove both.

    Args:
        text: The content of the project file.
        version: New version, or None to keep the static one.
        url: ``Source-Commit`` URL, or None to add none.
        name: What a message calls the file.

    Returns:
        The new content.

    Raises:
        Refusal: If a value cannot be written as a plain TOML string, or the
            rewritten file does not carry it.
    """
    for value in (version, url):
        if value is not None and re.search(r'["\\\s]', value):
            msg = f"value cannot be written into {name}: {value!r}"
            raise Refusal(msg)
    if version is not None:
        text = re.sub(
            r'(?m)^version = "[^"\r\n]*"',
            lambda _: f'version = "{version}"',
            text,
            count=1,
        )
    if url is not None:
        text = re.sub(
            r"(?m)^(\[project\.urls\])(\r?\n)",
            lambda m: f'{m[1]}{m[2]}Source-Commit = "{url}"{m[2]}',
            text,
            count=1,
        )
    try:
        project = tomllib.loads(text)["project"]
        written = (version is None or project["version"] == version) and (
            url is None or project["urls"]["Source-Commit"] == url
        )
    except (tomllib.TOMLDecodeError, KeyError) as exc:
        msg = f"rewrite of {name} failed verification: {exc}"
        raise Refusal(msg) from exc
    if not written:
        msg = f"rewrite of {name} failed verification"
        raise Refusal(msg)
    return text


def rewrite_pyproject(path: Path, version: str | None, url: str | None) -> None:
    """Write the version and ``Source-Commit`` into a project file.

    Args:
        path: The project file, rewritten in place.
        version: New version, or None to keep the static one.
        url: ``Source-Commit`` URL, or None to add none.

    Raises:
        Refusal: As :func:`stamped_project`; the file is unchanged then.
    """
    text = path.read_bytes().decode("utf-8")
    path.write_bytes(stamped_project(text, version, url, str(path)).encode("utf-8"))


def _metadata_name(dist: Path, names: list[str], suffix: str) -> str:
    hits = [n for n in names if n.count("/") == 1 and n.endswith(suffix)]
    if len(hits) != 1:
        msg = f"{dist.name}: expected one top-level *{suffix}, found {hits}"
        raise Refusal(msg)
    return hits[0]


def read_metadata(dist: Path) -> tuple[str, str | None]:
    """Return version and ``Source-Commit`` from a wheel's or sdist's own metadata.

    Args:
        dist: A ``.tar.gz`` sdist; any other name is read as a wheel.

    Returns:
        ``(version, url)``; ``url`` is None if the metadata names none.

    Raises:
        Refusal: If there is not exactly one top-level metadata file.
    """
    if dist.name.endswith(".tar.gz"):
        with tarfile.open(dist) as tar:
            member = _metadata_name(dist, tar.getnames(), "/PKG-INFO")
            stream = tar.extractfile(member)
            raw = stream.read() if stream else b""
    else:
        with zipfile.ZipFile(dist) as wheel:
            raw = wheel.read(_metadata_name(dist, wheel.namelist(), ".dist-info/METADATA"))
    meta = email.parser.HeaderParser().parsestr(raw.decode("utf-8"))
    urls = dict(line.split(", ", 1) for line in meta.get_all("Project-URL") or [])
    return meta["Version"], urls.get("Source-Commit")


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 of a file."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def check_dist(directory: Path, version: str, sha: str) -> list[str]:
    """Check every artifact of a development build before it is uploaded.

    Args:
        directory: Holds the five abi3 wheels, one per platform, and the sdist.
        version: The version every artifact must carry.
        sha: The GitLab SHA every ``Source-Commit`` must end in.

    Returns:
        ``sha256sum``-style lines, one per artifact.

    Raises:
        Refusal: If a file, its version, its ``Source-Commit`` or the set of
            wheels is wrong.
    """
    require_dev_version(version)
    files = sorted(directory.iterdir())
    wheels = [f for f in files if f.name.endswith(".whl")]
    sdists = [f for f in files if f.name.endswith(".tar.gz")]
    found_platforms = [
        system
        for wheel in wheels
        for system, pattern in _PLATFORMS.items()
        if re.fullmatch(rf"spectrafit_core-.+-{_ABI}-{pattern}\.whl", wheel.name)
    ]
    count = len(_PLATFORMS)
    if (
        sorted(found_platforms) != sorted(_PLATFORMS)
        or len(wheels) != count
        or len(sdists) != 1
        or len(files) != count + 1
    ):
        msg = f"need one sdist and one {_ABI} wheel per platform, got {[f.name for f in files]}"
        raise Refusal(msg)
    for dist in files:
        found, url = read_metadata(dist)
        if found != version:
            msg = f"{dist.name}: version {found!r}, expected {version!r}"
            raise Refusal(msg)
        if url is None or not url.endswith(sha):
            msg = f"{dist.name}: Source-Commit {url!r} does not end in {sha}"
            raise Refusal(msg)
    return [f"{sha256_file(f)}  {f.name}" for f in files]


def platform_wheel(directory: Path) -> Path:
    """Return the one abi3 wheel in ``directory`` for this system."""
    system = (sys.platform, platform.machine())
    pattern = rf"spectrafit_core-.+-{_ABI}-{_PLATFORMS.get(system, '(?!)')}\.whl"
    hits = [f for f in directory.iterdir() if re.fullmatch(pattern, f.name)]
    if len(hits) != 1:
        msg = f"expected one {_ABI} wheel for {system}, found {[f.name for f in hits]}"
        raise Refusal(msg)
    return hits[0]


def _ending(returncode: int) -> str:
    """Say how a process ended: the name of the signal, or the exit code."""
    try:
        return f"killed by {signal.Signals(-returncode).name}"
    except ValueError:
        return f"exit code {returncode}"


def _run_installed(interpreter: Path, code: str, what: str) -> str:
    """Run ``code`` with the interpreter of a venv, away from the checkout.

    Args:
        interpreter: The Python of the venv.
        code: The program.
        what: Its name in a refusal.

    Returns:
        What it printed.

    Raises:
        Refusal: If it fails, crashes or does not end in time.
    """
    try:
        result = subprocess.run(
            [interpreter, "-I", "-c", code],
            cwd=interpreter.parent,
            capture_output=True,
            text=True,
            check=False,
            timeout=_SMOKE_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        msg = f"{what} did not end within {_SMOKE_SECONDS} s"
        raise Refusal(msg) from exc
    if result.returncode:
        msg = f"{what} failed ({_ending(result.returncode)}): {result.stderr.strip()}"
        raise Refusal(msg)
    return result.stdout.strip()


@contextlib.contextmanager
def _installed(wheel: Path, python: str) -> Iterator[Path]:
    """Install ``wheel`` with ``uv`` into a throwaway venv and yield its interpreter."""
    with tempfile.TemporaryDirectory() as tmp:
        venv = Path(tmp) / "venv"
        interpreter = venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        for step, command in (
            (
                f"cannot create a CPython {python} venv",
                ["uv", "venv", "-q", "--python", python, venv],
            ),
            (
                f"cannot install {wheel}",
                ["uv", "pip", "install", "-q", "--python", interpreter, wheel.resolve()],
            ),
        ):
            if subprocess.run(command, check=False).returncode:
                raise Refusal(step)
        yield interpreter


def _smoke(interpreter: Path) -> None:
    for what, call in _SMOKE_CALLS.items():
        _run_installed(interpreter, _SMOKE_SETUP + call, what)
        print(f"smoke: {what} ok", flush=True)


def smoke(wheel: Path, python: str) -> None:
    """Install a finished wheel into a throwaway venv and run it.

    One evaluation, one description and three fits of a Gaussian without noise,
    whose parameters have to come back.

    Args:
        wheel: The wheel to install, with ``uv``.
        python: CPython version of the venv.

    Raises:
        Refusal: If the venv or the install fails, or a call crashes, hangs or
            gives a wrong answer.
    """
    with _installed(wheel, python) as interpreter:
        _smoke(interpreter)


def verify_binary(wheel: Path, sha: str, python: str) -> str:
    """Read the SHA compiled into a wheel, then run it as :func:`smoke` does.

    Args:
        wheel: The wheel to install, with ``uv``.
        sha: The commit ``capabilities()["core_sha"]`` must report.
        python: CPython version of the venv.

    Returns:
        The reported SHA.

    Raises:
        Refusal: If the venv, the install or the import fails, the SHA differs,
            or a call of the smoke run fails.
    """
    probe = (
        "import json; from spectrafit_core import _core; "
        'print(json.loads(_core.capabilities())["core_sha"])'
    )
    with _installed(wheel, python) as interpreter:
        got = _run_installed(interpreter, probe, "the import of the built binary")
        if got != sha:
            msg = f"binary core_sha '{got}' differs from HEAD {sha}"
            raise Refusal(msg)
        _smoke(interpreter)
    return got


def parse_sums(text: str) -> dict[str, str]:
    """Parse ``sha256sum`` output into ``{file name: digest}``.

    Raises:
        Refusal: If a line has another form, a name repeats or there is none.
    """
    sums: dict[str, str] = {}
    for line in filter(None, (raw.strip() for raw in text.splitlines())):
        digest, _, name = line.partition(" ")
        name = name.strip().removeprefix("*")
        if not _DIGEST.fullmatch(digest) or not name or name in sums or Path(name).name != name:
            msg = f"not a unique '<sha256>  <file name>' line: {line!r}"
            raise Refusal(msg)
        sums[name] = digest
    if not sums:
        msg = "no sha256 values given"
        raise Refusal(msg)
    return sums


def verify_sums(directory: Path, sums: dict[str, str]) -> None:
    """Refuse unless ``directory`` holds files and each has its listed SHA-256.

    Args:
        directory: The downloaded files.
        sums: ``{file name: digest}``; it may list more files than were downloaded.

    Raises:
        Refusal: If nothing was downloaded, a file is not listed or differs.
    """
    files = sorted(directory.iterdir())
    if not files:
        msg = f"nothing was downloaded into {directory}"
        raise Refusal(msg)
    for path in files:
        if sums.get(path.name) != sha256_file(path):
            msg = f"sha256 of {path.name} is not the one of the checked build"
            raise Refusal(msg)
        print(f"sha256 ok: {path.name}")


def fetch(version: str, sums: dict[str, str], out: Path, index: str = _TESTPYPI) -> None:
    """Download every file of one version from TestPyPI and compare the digests.

    Args:
        version: The released version.
        sums: ``{file name: digest}``; the version must have exactly these files.
        out: Empty or missing directory that receives the files.
        index: Index server, TestPyPI unless a test replaces it.

    Raises:
        Refusal: If the version text, the set of files or a digest is wrong, or
            ``out`` already holds files.
    """
    if not VERSION_TEXT.fullmatch(version):
        msg = f"not a version: {version!r}"
        raise Refusal(msg)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        msg = f"{out} is not empty"
        raise Refusal(msg)
    with urllib.request.urlopen(f"{index}/pypi/{NAME}/{version}/json", timeout=60) as response:
        urls = {entry["filename"]: entry["url"] for entry in json.load(response)["urls"]}
    if set(urls) != set(sums):
        msg = f"files of {version} are {sorted(urls)}, sha256 values are for {sorted(sums)}"
        raise Refusal(msg)
    for name, url in urls.items():
        with urllib.request.urlopen(url, timeout=600) as response:
            (out / name).write_bytes(response.read())
    verify_sums(out, sums)


def _outputs(**values: str) -> None:
    for key, value in values.items():
        print(f"{key}={value}")


def _resolve(ref: str, gitlab_sha: str | None, pyproject: Path) -> None:
    """Decide what the public upload builds, and print it for the workflow.

    Args:
        ref: The ref of the run; only ``main`` is uploaded.
        gitlab_sha: The commit that was asked for, or None for a start by a push. A push of a
            commit without trailer is work that was done on GitHub: nothing to upload, no error.
        pyproject: The project file.

    Raises:
        Refusal: If the ref, the trailer, the commit or the next pre-release is wrong.
    """
    if ref != "refs/heads/main":
        msg = f"development uploads run only from main, not from {ref!r}"
        raise Refusal(msg)
    if gitlab_sha is not None and not _SHA.fullmatch(gitlab_sha):
        msg = f"gitlab_sha must be 40 lowercase hex digits, got {gitlab_sha!r}"
        raise Refusal(msg)
    trailer = head_trailer()
    if trailer is None and gitlab_sha is None:
        print("nothing to upload: this commit did not come from GitLab", file=sys.stderr)
        _outputs(upload="false")
        return
    if trailer is None or gitlab_sha not in {None, trailer}:
        msg = f"HEAD trailer GitLab-Commit is {trailer}, the input is {gitlab_sha}"
        raise Refusal(msg)
    base = prerelease_base(pyproject)
    require_next(base, _git("tag", "--list").split())
    version = head_version(base)
    require_dev_version(version)
    _outputs(
        upload="true",
        version=version,
        core_sha=trailer,
        source_commit=source_commit_url(trailer),
    )


def _provenance(*, optional: bool) -> None:
    trailer = head_trailer()
    if trailer is None and not optional:
        msg = "HEAD has no GitLab-Commit trailer; a tagged release needs one"
        raise Refusal(msg)
    _outputs(core_sha=trailer or "", source_commit=source_commit_url(trailer) if trailer else "")


def _wheel_at(path: Path) -> Path:
    return platform_wheel(path) if path.is_dir() else path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stamp and check wheel provenance.")
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, *arguments: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name)
        for argument in arguments:
            sub.add_argument(argument)
        return sub

    add("version").add_argument("--pyproject", type=Path, default=Path("pyproject.toml"))
    stamp = add("stamp")
    stamp.add_argument("--pyproject", type=Path, default=Path("pyproject.toml"))
    stamp.add_argument("--version", default="")
    stamp.add_argument("--source-commit", default="")
    add("check-metadata", "dist", "expected_version", "url")
    resolve = add("resolve", "--ref")
    start = resolve.add_mutually_exclusive_group(required=True)
    start.add_argument("--gitlab-sha")
    start.add_argument("--automatic", action="store_true")
    resolve.add_argument("--pyproject", type=Path, default=Path("pyproject.toml"))
    add("provenance").add_argument("--optional", action="store_true")
    add("check-dist", "directory", "--version", "--sha")
    add("smoke", "path").add_argument("--python", default="3.13")
    add("verify-binary", "path", "sha").add_argument("--python", default="3.13")
    add("verify-sums", "directory", "sums")
    mirror = add("fetch", "release", "out")
    mirror.add_argument("--sums-env", default="MIRROR_SHA256")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run one subcommand.

    Args:
        argv: Command line without the program name.

    Returns:
        0 on success, 1 if a check refused.
    """
    args = _parser().parse_args(argv)
    try:
        match args.command:
            case "version":
                print(head_version(base_version(args.pyproject)))
            case "stamp":
                rewrite_pyproject(args.pyproject, args.version or None, args.source_commit or None)
            case "check-metadata":
                found = read_metadata(Path(args.dist))
                return int(found != (args.expected_version, args.url))
            case "resolve":
                _resolve(args.ref, args.gitlab_sha, args.pyproject)
            case "provenance":
                _provenance(optional=args.optional)
            case "check-dist":
                print("\n".join(check_dist(Path(args.directory), args.version, args.sha)))
            case "smoke":
                smoke(_wheel_at(Path(args.path)), args.python)
            case "verify-binary":
                path = _wheel_at(Path(args.path))
                print(f"core_sha: {verify_binary(path, args.sha, args.python)}")
            case "verify-sums":
                sums = parse_sums(Path(args.sums).read_text(encoding="utf-8"))
                verify_sums(Path(args.directory), sums)
            case "fetch":
                sums = parse_sums(os.environ.get(args.sums_env, ""))
                fetch(args.release, sums, Path(args.out))
    except Refusal as exc:
        print(f"ERROR stamp_dev_version: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
