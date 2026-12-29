"""The wheels and the sdist are looked at for private content on GitLab, before a tag.

GitHub builds the files, but it does not have the settings of ``scripts/check_export.py``. So
``check:sdist`` packs the sdist on GitLab before a merge into the default branch, and
``testpypi:mirror`` looks at the finished wheels and sdist of the development upload when it fetches
them. The scripts of both jobs are run here with stand-ins for the tools that build and download.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.meta import test_develop_pytest_junit as rules
from tests.meta.test_check_export import _private_files, _sdist, _wheel

ROOT = Path(__file__).resolve().parents[2]
_INTO_MAIN = {
    "CI_PIPELINE_SOURCE": "merge_request_event",
    "CI_MERGE_REQUEST_TARGET_BRANCH_NAME": "main",
}


@pytest.mark.parametrize(
    ("variables", "when"),
    [
        (_INTO_MAIN, "on_success"),
        ({**_INTO_MAIN, "CI_MERGE_REQUEST_TARGET_BRANCH_NAME": "develop"}, None),
        ({"CI_COMMIT_BRANCH": "main", "CI_PIPELINE_SOURCE": "push"}, "on_success"),
        ({"CI_COMMIT_BRANCH": "develop", "CI_PIPELINE_SOURCE": "push"}, "manual"),
        ({"CI_COMMIT_BRANCH": "feat/example", "CI_PIPELINE_SOURCE": "push"}, None),
        ({"CI_COMMIT_TAG": "v9.9.9", "CI_PIPELINE_SOURCE": "push"}, "on_success"),
        ({**_INTO_MAIN, "CI_IMAGE_REBUILD": "true"}, None),
    ],
)
def test_the_sdist_is_checked_on_the_way_to_a_tag(
    variables: dict[str, str],
    when: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(rules.PIPELINES, "case", variables)
    job = rules._jobs()["check:sdist"]
    assert rules.job_when(job, "case") == when
    assert not job.get("allow_failure")
    failing = [rule for rule in job["rules"] if rule.get("allow_failure")]
    assert all(rule["when"] == "manual" for rule in failing)


def _world(tmp_path: Path) -> tuple[Path, Path]:
    """A checkout with made-up settings, and a directory for the stand-ins of the tools."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    _private_files(checkout)
    (checkout / "scripts").symlink_to(ROOT / "scripts")
    tools = tmp_path / "bin"
    tools.mkdir()
    return checkout, tools


def _tool(tools: Path, name: str, script: str) -> None:
    (tools / name).write_text(f"#!/bin/bash\n{script}\n", encoding="utf-8")
    (tools / name).chmod(0o755)


def _run_job(job: str, checkout: Path, tools: Path, **env: str) -> subprocess.CompletedProcess[str]:
    script = "\n".join(rules._jobs()[job]["script"])
    return subprocess.run(
        ["bash", "-eo", "pipefail", "-c", script],
        cwd=checkout,
        env={"PATH": f"{tools}{os.pathsep}/usr/bin{os.pathsep}/bin", **env},
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("content", ["clean", "ran on bigbox", None])
def test_the_job_packs_and_checks_the_sdist(tmp_path: Path, content: str | None) -> None:
    checkout, tools = _world(tmp_path)
    ready = tmp_path / "ready.tar.gz"
    _sdist(ready, {"Cargo.toml": content or ""})
    # The comparison needs a whole repository; its own tests have one.
    _tool(
        tools,
        "python3",
        f'if [[ "$1" == */dist_compare.py ]]; then echo "$*" > {tmp_path}/compared; exit 0; fi\n'
        f'exec {sys.executable} "$@"',
    )
    # `maturin sdist --out DIR`; without content nothing is packed.
    copy = f'cp {ready} "${{@: -1}}/p-1.tar.gz"' if content else ":"
    _tool(tools, "uv", f'[[ "$*" == *"maturin sdist --out "* ]] && mkdir -p "${{@: -1}}" && {copy}')
    done = _run_job("check:sdist", checkout, tools)
    assert (done.returncode == 0) is (content == "clean"), done.stdout + done.stderr
    assert "bigbox" not in done.stdout + done.stderr
    if content == "clean":
        call = "scripts/dist_compare.py target/check-sdist --commit HEAD\n"
        assert (tmp_path / "compared").read_text() == call


@pytest.mark.parametrize("place", ["none", "wheel", "sdist"])
def test_a_public_version_is_checked_before_it_is_copied(tmp_path: Path, place: str) -> None:
    checkout, tools = _world(tmp_path)
    ready = tmp_path / "ready"
    ready.mkdir()
    _wheel(ready / "p.whl", {"pkg/a.py": "bigbox" if place == "wheel" else "x"})
    _sdist(ready / "p.tar.gz", {"Cargo.toml": "bigbox" if place == "sdist" else "x"})
    calls = tmp_path / "calls"
    _tool(
        tools,
        "python3",
        f'case "$*" in\n*" fetch "*) cp {ready}/* "${{@: -1}}";;\n'
        f'*" smoke "*) echo smoke >> {calls};;\n*) exec {sys.executable} "$@";;\nesac',
    )
    _tool(tools, "uv", f"echo upload >> {calls}")
    done = _run_job(
        "testpypi:mirror",
        checkout,
        tools,
        MIRROR_VERSION="1.2.0a1.dev20261231235959",
        CI_JOB_TOKEN="x",
        CI_API_V4_URL="https://gitlab.example/api/v4",
        CI_PROJECT_ID="1",
        TMPDIR=str(tmp_path),
    )
    assert (done.returncode == 0) is (place == "none"), done.stdout + done.stderr
    done_calls = calls.read_text().split() if calls.exists() else []
    assert done_calls == (["smoke", "smoke", "upload"] if place == "none" else [])


def test_the_packed_sdist_is_never_part_of_the_next_one() -> None:
    """The job writes into an ignored folder, so a second run packs the same files."""
    (line,) = [
        line for line in rules._jobs()["check:sdist"]["script"][0].splitlines() if "maturin" in line
    ]
    out = line.split()[-1]
    done = subprocess.run(["git", "check-ignore", "-q", f"{out}/x.tar.gz"], cwd=ROOT, check=False)
    assert done.returncode == 0


@pytest.mark.parametrize("good", [True, False])
def test_the_development_wheel_is_compared_with_its_commit(tmp_path: Path, good: bool) -> None:
    """The comparison of the release runs on every wheel of ``develop``, before it can be uploaded."""
    checkout, tools = _world(tmp_path)
    calls = tmp_path / "calls"
    (checkout / "scripts").unlink()
    (checkout / "scripts").mkdir()
    _tool(checkout / "scripts", "dev_wheel_build.sh", f'echo "build $*" >> {calls}')
    _tool(tools, "git", "echo abc")
    _tool(
        tools,
        "python3",
        f'case "$*" in\n*" version") echo 1.2.dev3;;\n'
        f'*) echo "$*" >> {calls}; exit {0 if good else 1};;\nesac',
    )
    done = _run_job(
        "dev-wheel:build",
        checkout,
        tools,
        CI_PROJECT_URL="https://gitlab.example/grp/core",
        CI_PROJECT_DIR="/builds/grp/core",
    )
    assert (done.returncode == 0) is good, done.stderr
    build, compare = calls.read_text().splitlines()
    assert build == "build --build-only"
    assert compare == (
        "scripts/dist_compare.py target/dev-wheel --commit HEAD --version 1.2.dev3 "
        "--source-commit https://gitlab.example/grp/core/-/commit/abc --checkout /builds/grp/core"
    )


def test_a_refused_wheel_stops_the_upload_job() -> None:
    needs = rules._jobs()["dev-wheel:publish"]["needs"]
    assert {"job": "dev-wheel:build", "artifacts": True} in needs
    assert not rules._jobs()["dev-wheel:build"].get("allow_failure")
