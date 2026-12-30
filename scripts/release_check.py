#!/usr/bin/env python3
"""Checks between the build of a release, TestPyPI and PyPI.

The files of a version are built once. Their SHA-256 values, written by the build job, are the
measure for every later step: what an index holds under the same version has to be equal to them.

``index VERSION --index testpypi|pypi`` compares the index with the build before an upload and writes
``upload=true`` or ``upload=false`` for the workflow:

* the version is not there, or only a part of its files after an upload that broke off: upload;
* all files are there and equal: nothing to do, so a second run of the same version is green;
* a file is there with another content, or one that was not built: refused. The number belongs to
  another build. No other number is taken in its place.

With ``--complete`` the same comparison runs after the upload, and is repeated until the index shows
every file, because it does not show them at once.

``releasable DIR`` reads the version from the metadata of every file and refuses unless all have the
same final version or pre-release. A development version never gets past it, whatever its files are
called. It stands directly before PyPI, where a version cannot be taken back.

``tag TAG --main REF`` runs before the build. The tag has to be ``v`` with the version in the
spelling of the index (``v1.2.0a1``), its commit has to be on ``REF``, and ``pyproject.toml`` and
``Cargo.toml`` have to carry that version (``1.2.0-alpha.1`` there).

``mirror TAG --github REF`` is for the maintainer who sets the tag. The release is tagged on GitLab
first. The command then prints the one sync on ``REF`` whose ``GitLab-Commit`` trailer names the
tagged commit; that commit gets the same tag on GitHub. It only reads, and it refuses while the
publish hold exists.

``approval ENVIRONMENT`` asks GitHub for the settings of an environment and refuses unless a person
has to approve its jobs. GitHub creates a missing environment by itself, without that rule. It reads
``GITHUB_REPOSITORY``, ``GITHUB_API_URL`` and ``GITHUB_TOKEN``; the token of the workflow is enough,
with the permission ``actions: read``.

``pipeline COMMIT`` asks GitHub for the commit statuses of a commit and refuses unless the newest one
named ``gitlab/full-pipeline`` is a success set by the bot of the sync. An urgent repair can reach
GitHub before the pipeline on GitLab has ended; it cannot be released before. It reads the same three
variables, with the permission ``statuses: read``.

The SHA-256 values are read from the environment variable ``SUMS``, in the form of ``sha256sum``. A
workflow hands them on as the output of a job, which no later job can change.

Standard library only, so that it runs on a bare runner. Exit codes: 0 success, 1 a check refused,
2 wrong usage.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import tomllib
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from publish_hold import refusal, repo_root
from stamp_dev_version import (
    NAME,
    SYNC_COMMITTER,
    VERSION_TEXT,
    Refusal,
    parse_sums,
    read_metadata,
    release_key,
)

INDEXES = {"testpypi": "https://test.pypi.org", "pypi": "https://pypi.org"}
"""The address of each index."""

TESTED_CONTEXT = "gitlab/full-pipeline"
"""The commit status that ``publish_sync.py --mark-tested`` sets."""

_SOURCE_VERSION = re.compile(r"([0-9]+\.[0-9]+\.[0-9]+)-(alpha|beta|rc)\.([0-9]+)")
_PHASES = {"alpha": "a", "beta": "b", "rc": "rc"}
_ATTEMPTS = 20
_WAIT_SECONDS = 20
_sleep = time.sleep


def published_files(version: str, index: str) -> dict[str, str]:
    """Ask an index for the files of one version.

    Args:
        version: The version.
        index: A key of :data:`INDEXES`.

    Returns:
        ``{file name: SHA-256}``, empty if the index does not know the version.

    Raises:
        Refusal: If ``version`` is not the text of a version, or the index does not answer.
    """
    if not VERSION_TEXT.fullmatch(version):
        raise Refusal(f"not a version: {version!r}")
    address = f"{INDEXES[index]}/pypi/{NAME}/{version}/json"
    try:
        with urllib.request.urlopen(address, timeout=60) as response:
            entries = json.load(response)["urls"]
            return {entry["filename"]: entry["digests"]["sha256"] for entry in entries}
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return {}
        raise Refusal(f"{index} answers {exc.code} for {version}") from exc
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise Refusal(f"no usable answer of {index} for {version}: {type(exc).__name__}") from exc


def missing_files(found: dict[str, str], sums: dict[str, str]) -> set[str]:
    """Compare the files of an index with those of the build.

    Args:
        found: ``{file name: SHA-256}`` of the index.
        sums: The same of the build.

    Returns:
        The built files that the index does not have.

    Raises:
        Refusal: If the index has a file that was not built, or one with another content.
    """
    other = sorted(name for name, digest in found.items() if sums.get(name) != digest)
    if other:
        raise Refusal(f"the index has this version from another build, these files differ: {other}")
    return set(sums) - set(found)


def wait_for_files(version: str, index: str, sums: dict[str, str], attempts: int) -> None:
    """Return as soon as the index has every built file with the same content.

    Args:
        version: The version.
        index: A key of :data:`INDEXES`.
        sums: ``{file name: SHA-256}`` of the build.
        attempts: How often to ask.

    Raises:
        Refusal: At once if a file differs, or if files are missing after the last attempt.
    """
    reason = ""
    for attempt in range(attempts):
        if attempt:
            _sleep(_WAIT_SECONDS)
        try:
            found = published_files(version, index)
        except Refusal as exc:
            reason = str(exc)
            continue
        missing = missing_files(found, sums)
        if not missing:
            return
        reason = f"{index} does not have {sorted(missing)}"
    raise Refusal(f"{version} is not complete after {attempts} attempts: {reason}")


def index_spelling(version: str) -> str:
    """Return a version of the source files as an index spells it: ``1.2.0-alpha.1`` is ``1.2.0a1``.

    Args:
        version: The version of ``pyproject.toml`` or ``Cargo.toml``.

    Returns:
        The other spelling, or ``version`` itself if it is not a pre-release of that form.
    """
    match = _SOURCE_VERSION.fullmatch(version)
    return f"{match[1]}{_PHASES[match[2]]}{match[3]}" if match else version


def releasable(directory: Path) -> str:
    """Return the version of the files in ``directory`` if it may go to PyPI.

    Args:
        directory: The wheels and the sdist.

    Returns:
        Their version.

    Raises:
        Refusal: If there is no file, the versions differ, or it is neither a final version nor an
            alpha, beta or release candidate.
    """
    versions = {path.name: read_metadata(path)[0] for path in sorted(directory.iterdir())}
    if len(set(versions.values())) != 1:
        raise Refusal(f"need files of one version, found {versions}")
    version = next(iter(versions.values()))
    if release_key(version) is None:
        raise Refusal(f"{version!r} is no release and never goes to PyPI")
    return version


def check_tag(tag: str, main: str) -> None:
    """Refuse a tag that does not name a release on the main branch.

    Args:
        tag: The name of the tag. Its commit is checked out.
        main: The ref of the main branch.

    Raises:
        Refusal: If the tag has another form, its commit is not on ``main``, or a source file has
            another version.
    """
    expected = tag.removeprefix("v")
    if tag != f"v{expected}" or release_key(expected) is None:
        raise Refusal(f"tag {tag!r} is not v and a release, such as v1.2.0a1 or v1.2.0")
    command = ["git", "merge-base", "--is-ancestor", "HEAD", main]
    if subprocess.run(command, capture_output=True, check=False).returncode:
        raise Refusal(f"the commit of {tag} is not on {main}, or this clone does not have {main}")
    for name, keys in (
        ("pyproject.toml", ("project", "version")),
        ("Cargo.toml", ("workspace", "package", "version")),
    ):
        value: object = tomllib.loads(Path(name).read_text(encoding="utf-8"))
        for key in keys:
            value = value.get(key) if isinstance(value, dict) else None
        if not isinstance(value, str) or index_spelling(value) != expected:
            raise Refusal(f"{name} has version {value!r}, the tag is {tag}")


def _git(*args: str) -> str:
    done = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
    if done.returncode:
        raise Refusal(f"git {args[0]} failed: {done.stderr.strip()}")
    return done.stdout


def mirror_commit(tag: str, github: str) -> str:
    """Return the commit on GitHub that holds the same state as a tag on GitLab.

    Args:
        tag: The tag, already set on the commit of GitLab.
        github: The ref of the main branch of GitHub, fetched before.

    Returns:
        The hash of the one sync on ``github`` whose trailer names the tagged commit.

    Raises:
        Refusal: If the publish hold exists, the tag or the ref is unknown, or not exactly one
            commit names the tagged one, for example because the sync has not landed yet.
    """
    held = refusal(repo_root(), f"the tag {tag} for GitHub")
    if held:
        raise Refusal(held)
    source = _git("rev-parse", "--verify", f"refs/tags/{tag}^{{commit}}").strip()
    # An address can hold a blank or a carriage return, but no NUL.
    trailer = "%H%x00%ce%x00%(trailers:key=GitLab-Commit,valueonly,separator=%x20)"
    log = _git("log", "--first-parent", f"--format={trailer}", github, "--")
    commits = [line.split("\0") for line in log.split("\n")]
    found = [commit[0] for commit in commits if commit[1:] == [SYNC_COMMITTER, source]]
    if len(found) != 1:
        raise Refusal(f"{len(found)} commits on {github} name {source}, the commit of {tag}")
    return found[0]


def _ask_github(path: str, subject: str) -> object:
    """Return the answer of the REST API of GitHub for a path of this repository.

    Args:
        path: The path behind the name of the repository.
        subject: What is asked for, for the message.

    Raises:
        Refusal: If GitHub does not answer with JSON.
    """
    api = os.environ.get("GITHUB_API_URL", "https://api.github.com")
    request = urllib.request.Request(
        f"{api}/repos/{os.environ.get('GITHUB_REPOSITORY', '')}/{path}",
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {os.environ.get('GITHUB_TOKEN', '')}",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        raise Refusal(f"GitHub answers {exc.code} for {subject}") from exc
    except (OSError, ValueError) as exc:
        raise Refusal(f"no usable answer for {subject}: {type(exc).__name__}") from exc


def check_pipeline(commit: str) -> None:
    """Refuse a commit for which the full pipeline on GitLab has not passed.

    Args:
        commit: The full hash of the commit on GitHub.

    Raises:
        Refusal: If the newest status of that name is missing, is no success or is from someone else.
    """
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise Refusal(f"not the full hash of a commit: {commit!r}")
    # The newest status comes first. The bot is known by its number, which its address starts with.
    answer = _ask_github(f"commits/{commit}/statuses?per_page=100", f"the statuses of {commit}")
    bot = int(SYNC_COMMITTER.partition("+")[0])
    try:
        found = [entry for entry in answer if entry["context"] == TESTED_CONTEXT]  # ty: ignore[not-iterable]
        good = bool(found) and found[0]["state"] == "success" and found[0]["creator"]["id"] == bot
    except (KeyError, TypeError) as exc:
        raise Refusal(f"no usable answer for the statuses of {commit}") from exc
    if not good:
        raise Refusal(
            f"{commit} has no status {TESTED_CONTEXT} from the sync: its full pipeline on GitLab has "
            "not passed yet. When it has, run the failed job again",
        )


def check_approval(environment: str) -> None:
    """Refuse an environment that lets a job run without the approval of a person.

    Args:
        environment: The name of the environment on GitHub.

    Raises:
        Refusal: If it does not exist, cannot be read or has no reviewer.
    """
    answer = _ask_github(f"environments/{environment}", f"the environment {environment!r}")
    try:
        rules = answer["protection_rules"]  # ty: ignore[not-subscriptable]
        asked = any(r["type"] == "required_reviewers" and r.get("reviewers") for r in rules)
    except (KeyError, TypeError) as exc:
        reason = type(exc).__name__
        raise Refusal(f"no usable answer for the environment {environment!r}: {reason}") from exc
    if not asked:
        raise Refusal(
            f"the environment {environment!r} has no required reviewer, so nobody would be asked",
        )


def _index(version: str, index: str, attempts: int | None) -> None:
    sums = parse_sums(os.environ.get("SUMS", ""))
    if attempts is not None:
        wait_for_files(version, index, sums, attempts)
        print(f"{index} has all {len(sums)} files of {version}, equal to the build")
        return
    missing = missing_files(published_files(version, index), sums)
    print(f"{len(missing)} of {len(sums)} files are missing on {index}", file=sys.stderr)
    print(f"upload={'true' if missing else 'false'}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare a release with its build.")
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index")
    index.add_argument("version")
    index.add_argument("--index", choices=sorted(INDEXES), required=True)
    index.add_argument("--complete", action="store_true")
    index.add_argument("--attempts", type=int, default=_ATTEMPTS)
    commands.add_parser("releasable").add_argument("directory", type=Path)
    commands.add_parser("approval").add_argument("environment")
    commands.add_parser("pipeline").add_argument("commit")
    tag = commands.add_parser("tag")
    tag.add_argument("tag")
    tag.add_argument("--main", required=True)
    mirror = commands.add_parser("mirror")
    mirror.add_argument("tag")
    mirror.add_argument("--github", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run one check.

    Args:
        argv: Command line without the program name.

    Returns:
        0 on success, 1 if the check refused.
    """
    args = _parser().parse_args(argv)
    try:
        match args.command:
            case "index":
                _index(args.version, args.index, args.attempts if args.complete else None)
            case "releasable":
                print(f"{releasable(args.directory)} may go to PyPI")
            case "approval":
                check_approval(args.environment)
                print(f"a person has to approve every job of {args.environment}")
            case "pipeline":
                check_pipeline(args.commit)
                print(f"the full pipeline on GitLab has passed for {args.commit}")
            case "mirror":
                print(mirror_commit(args.tag, args.github))
            case _:
                check_tag(args.tag, args.main)
                print(f"{args.tag} is on {args.main} and has the version of the source")
    except Refusal as exc:
        print(f"ERROR release_check: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
