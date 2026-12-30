"""The whole shape of the two workflows that upload, and what a failing check does to them.

``release.yml`` and ``testpypi-dev.yml`` cannot be tried without an upload. So everything that decides
whether, when and where they upload is written down here once more: the start, the order and the
condition of each job, its environment, its rights, its outputs, the condition of each step and the
inputs of the upload. A change of the workflow has to be made in both places, on purpose.

The second half runs every step that calls a check of the repository, with a check that fails. The
step has to fail too. ``|| true`` behind a check is found that way, however it is written.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
RELEASE = "release.yml"
DEVELOPMENT = "testpypi-dev.yml"

_TAG = "github.event_name == 'push' && startsWith(github.ref, 'refs/tags/v')"
_BUILD = "./.github/workflows/build-wheels.yml"
_OF_INDEX = {"upload": "${{ steps.index.outputs.upload }}"}
_PACKAGE = "https://{}/p/spectrafit-core"


def _load(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def _from(job: str, *names: str) -> dict[str, str]:
    """The inputs ``names`` of the build, each from the output of ``job`` with the same name."""
    return {name: f"${{{{ needs.{job}.outputs.{name} }}}}" for name in names}


_JOBS = {
    RELEASE: {
        "provenance": {
            "permissions": {"contents": "read", "statuses": "read"},
            "outputs": {
                "core_sha": "${{ steps.read.outputs.core_sha }}",
                "source_commit": "${{ steps.read.outputs.source_commit }}",
                "commit": "${{ steps.commit.outputs.commit }}",
            },
        },
        "build": {
            "needs": "provenance",
            "uses": _BUILD,
            "with": _from("provenance", "core_sha", "source_commit"),
        },
        "compare": {"needs": ["provenance", "build"]},
        "version-guard": {
            "needs": "build",
            "if": _TAG,
            "outputs": {
                "version": "${{ steps.guard.outputs.version }}",
                "is_prerelease": "${{ steps.guard.outputs.is_prerelease }}",
            },
        },
        "sbom": {
            "needs": "build",
            "permissions": {"contents": "read"},
            "outputs": {"artifact_id": "${{ steps.upload.outputs.artifact-id }}"},
        },
        "attest": {
            "needs": ["build", "compare", "version-guard"],
            "if": _TAG,
            "permissions": {"contents": "read", "id-token": "write", "attestations": "write"},
        },
        "testpypi-state": {
            "needs": ["build", "compare", "version-guard"],
            "if": _TAG,
            "outputs": _OF_INDEX,
        },
        "publish-testpypi": {
            "needs": [
                "provenance",
                "build",
                "compare",
                "sbom",
                "attest",
                "version-guard",
                "testpypi-state",
            ],
            "if": _TAG,
            "environment": {"name": "testpypi", "url": _PACKAGE.format("test.pypi.org")},
            "permissions": {"id-token": "write"},
        },
        "verify-testpypi": {"needs": ["build", "version-guard", "publish-testpypi"], "if": _TAG},
        "pypi-guard": {
            "needs": ["build", "version-guard", "verify-testpypi"],
            "if": _TAG,
            "permissions": {"contents": "read", "actions": "read"},
            "outputs": _OF_INDEX,
        },
        "publish-pypi": {
            "needs": ["provenance", "build", "compare", "version-guard", "pypi-guard"],
            "if": _TAG,
            "environment": {"name": "pypi", "url": _PACKAGE.format("pypi.org")},
            "permissions": {"id-token": "write"},
        },
        "verify-pypi": {"needs": ["build", "version-guard", "publish-pypi"], "if": _TAG},
        "github-release": {
            "needs": ["provenance", "build", "sbom", "version-guard", "verify-pypi"],
            "if": _TAG,
            "permissions": {"contents": "write"},
        },
    },
    DEVELOPMENT: {
        "resolve": {
            "outputs": {
                name: f"${{{{ steps.resolve.outputs.{name} }}}}"
                for name in ("upload", "version", "core_sha", "source_commit")
            },
        },
        "build": {
            "needs": "resolve",
            "if": "needs.resolve.outputs.upload == 'true'",
            "uses": _BUILD,
            "with": _from("resolve", "version", "core_sha", "source_commit"),
        },
        "compare": {"needs": ["resolve", "build"]},
        "check": {"needs": ["resolve", "build"]},
        "index": {"needs": ["resolve", "build", "compare", "check"], "outputs": _OF_INDEX},
        "publish": {
            "needs": ["build", "compare", "check", "index"],
            "environment": {"name": "testpypi-dev", "url": _PACKAGE.format("test.pypi.org")},
            "permissions": {"id-token": "write"},
        },
        "verify": {"needs": ["resolve", "build", "publish"]},
    },
}
"""Each job without its steps and the keys of :data:`_FREE`; a key that is not here is not there."""

_FREE = {"name", "runs-on", "strategy", "defaults", "env", "steps"}

_TESTPYPI = {"repository-url": "https://test.pypi.org/legacy/", "skip-existing": True}
_UPLOADS = {
    (RELEASE, "publish-testpypi"): ("needs.testpypi-state.outputs.upload == 'true'", _TESTPYPI),
    (RELEASE, "publish-pypi"): (
        "needs.pypi-guard.outputs.upload == 'true'",
        {"skip-existing": True},
    ),
    (DEVELOPMENT, "publish"): ("needs.index.outputs.upload == 'true'", _TESTPYPI),
}
"""The condition and all inputs of each upload. PyPI is the address if none is given."""

_STEPS_WITH_A_CONDITION = {
    (RELEASE, "provenance"): ["startsWith(github.ref, 'refs/tags/v')"] * 2,
    (DEVELOPMENT, "check"): ["matrix.os == 'ubuntu-latest' && matrix.python-version == '3.13'"],
    **{upload: [condition] for upload, (condition, _) in _UPLOADS.items()},
}


@pytest.mark.parametrize("workflow", [RELEASE, DEVELOPMENT])
def test_every_job_has_the_written_order_rights_and_conditions(workflow: str) -> None:
    jobs = _load(workflow)["jobs"]
    found = {n: {k: v for k, v in job.items() if k not in _FREE} for n, job in jobs.items()}
    assert found == _JOBS[workflow]


@pytest.mark.parametrize(
    ("workflow", "group"),
    [(RELEASE, "release-${{ github.ref }}"), (DEVELOPMENT, "testpypi-dev")],
)
def test_one_run_at_a_time_and_none_is_broken_off(workflow: str, group: str) -> None:
    """A second run waits. An upload that is stopped half way leaves a part of the files."""
    assert _load(workflow)["concurrency"] == {"group": group, "cancel-in-progress": False}


@pytest.mark.parametrize("workflow", [RELEASE, DEVELOPMENT])
def test_the_runs_have_no_other_right_and_no_other_key(workflow: str) -> None:
    data = _load(workflow)
    assert data["permissions"] == {"contents": "read"}
    assert set(data) == {"name", True, "permissions", "concurrency", "jobs"}


def test_the_uploads_go_where_they_are_meant_to() -> None:
    found = {
        (workflow, job): (step.get("if"), step["with"])
        for workflow in (RELEASE, DEVELOPMENT)
        for job, spec in _load(workflow)["jobs"].items()
        for step in spec.get("steps", [])
        if "pypi-publish" in step.get("uses", "")
    }
    assert found == _UPLOADS


def test_no_other_step_can_be_left_out_or_fail_in_silence() -> None:
    conditions: dict[tuple[str, str], list[str]] = {}
    for workflow in (RELEASE, DEVELOPMENT):
        for job, spec in _load(workflow)["jobs"].items():
            for step in spec.get("steps", []):
                assert "continue-on-error" not in step, (workflow, job)
                if "if" in step:
                    conditions.setdefault((workflow, job), []).append(step["if"])
    assert conditions == _STEPS_WITH_A_CONDITION


# --- a check that fails --------------------------------------------------------

_STUB = """#!/bin/bash
# Stands for python, uvx and sha256sum: fails if its call has the words of FAILS, and notes the call.
echo "$(basename "$0") $*" >> "$CALLS"
if [ -n "$FAILS" ] && [[ "$(basename "$0") $*" == *"$FAILS"* ]]; then exit 1; fi
case "$*" in
  "-m venv "*) mkdir -p "$3/bin"; ln -s "$0" "$3/bin/python" ;;
  *"pip download"*) mkdir -p "$WORK/wheel"; touch "$WORK/wheel/a.whl" ;;
esac
"""

_CALL = re.compile(
    r"(?:python3?|uvx) (?:scripts/\S+ \S+|(?:--\S+ \S+ )*twine check)|sha256sum --strict",
)


def _checks() -> list[tuple[str, str, str, str]]:
    """Each call of a check in a step: workflow, job, script of the step and the call."""
    return [
        (workflow, job, step["run"], call)
        for workflow in (RELEASE, DEVELOPMENT, "build-wheels.yml")
        for job, spec in _load(workflow)["jobs"].items()
        for step in spec.get("steps", [])
        for call in _CALL.findall(step.get("run", ""))
    ]


def _run(script: str, folder: Path, fails: str) -> tuple[int, str]:
    """Run a step as GitHub does, without network, and return its exit code and the calls.

    The ref is a branch: for a tag, ``provenance`` expands an empty list, which the old bash of macOS
    takes for an unset variable. The runner has a newer one.
    """
    tools = folder / "bin"
    tools.mkdir(parents=True)
    for name in ("python", "python3", "uvx", "sha256sum"):
        (tools / name).write_text(_STUB, encoding="utf-8")
        (tools / name).chmod(0o755)
    (tools / "sleep").write_text("#!/bin/bash\n", encoding="utf-8")
    (tools / "sleep").chmod(0o755)
    (folder / "dist").mkdir()
    (folder / "dist" / "a.whl").touch()
    work = folder / "work"
    work.mkdir()
    env = {
        "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}",
        "CALLS": str(folder / "calls"),
        "FAILS": fails,
        "WORK": str(work),
        "SUMS": f"{'a' * 64}  a.whl",
        "EVENT": "push",
        "GIT_REF": "refs/heads/main",
        "GITHUB_OUTPUT": str(folder / "output"),
        "GITHUB_ENV": str(folder / "env"),
        "RUNNER_OS": "Linux",
        **dict.fromkeys(("TAG", "VERSION", "CORE_SHA", "SOURCE_COMMIT", "PYTHON_VERSION"), "x"),
        **dict.fromkeys(("GITLAB_SHA", "INPUT_VERSION"), "x"),
    }
    done = subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", script],
        cwd=folder,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    calls = folder / "calls"
    return done.returncode, (calls.read_text() if calls.exists() else "") + done.stderr


_SUMS = "sha256sum --strict"
_INDEX = "release_check.py index"
_VERIFY = [_INDEX, "stamp_dev_version.py verify-sums"]
_KNOWN = {
    (RELEASE, "provenance"): [
        "release_check.py tag",
        "release_check.py pipeline",
        "stamp_dev_version.py provenance",
    ],
    (RELEASE, "compare"): [_SUMS, "dist_compare.py dist"],
    (RELEASE, "testpypi-state"): [_INDEX],
    (RELEASE, "publish-testpypi"): [_SUMS],
    (RELEASE, "verify-testpypi"): _VERIFY,
    (RELEASE, "pypi-guard"): ["release_check.py approval", "release_check.py releasable", _INDEX],
    (RELEASE, "publish-pypi"): [_SUMS],
    (RELEASE, "verify-pypi"): _VERIFY,
    (DEVELOPMENT, "resolve"): ["stamp_dev_version.py resolve"],
    (DEVELOPMENT, "compare"): [_SUMS, "dist_compare.py dist"],
    (DEVELOPMENT, "check"): [
        "stamp_dev_version.py check-dist",
        "stamp_dev_version.py verify-sums",
        "stamp_dev_version.py verify-binary",
    ],
    (DEVELOPMENT, "index"): [_INDEX],
    (DEVELOPMENT, "publish"): [_SUMS],
    (DEVELOPMENT, "verify"): _VERIFY,
    ("build-wheels.yml", "build-wheels"): [
        "stamp_dev_version.py stamp",
        "check_wheel_requirements.py dist",
        "stamp_dev_version.py smoke",
    ],
    ("build-wheels.yml", "build-sdist"): ["stamp_dev_version.py stamp"],
    ("build-wheels.yml", "build"): ["--with packaging==26.2 --from twine==7.0.0 twine check"],
}
"""The checks of each job, in their order."""


def test_the_checks_are_the_known_ones() -> None:
    """A check that is taken out of a job is missed here, and a new one has to be added."""
    found: dict[tuple[str, str], list[str]] = {}
    for workflow, job, _, call in _checks():
        name = re.sub(r"^(python3?|uvx) (scripts/)?", "", call)
        found.setdefault((workflow, job), []).append(name)
    assert found == _KNOWN


@pytest.mark.parametrize(
    ("script", "call"),
    [pytest.param(s, c, id=f"{w}-{j}-{c}".replace("scripts/", "")) for w, j, s, c in _checks()],
)
def test_a_failing_check_fails_its_step(tmp_path: Path, script: str, call: str) -> None:
    words = call.split(" ", 1)[1]
    code, log = _run(script, tmp_path / "good", "")
    assert code == 0, log
    assert words in log
    code, log = _run(script, tmp_path / "bad", words)
    assert code != 0, log
