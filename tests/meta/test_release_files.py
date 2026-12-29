"""One set of files goes from the build to the index, in both upload workflows.

The build job writes the SHA-256 of each file and the number of the artifact. Every later job takes
the files by that number, and each upload job compares them with those values before it uploads.
The steps are run here as GitHub runs them, on made-up files.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

from tests.meta.shell_tools import search_path

_WORKFLOWS = Path(__file__).resolve().parents[2] / ".github/workflows"
_UPLOADS = [
    ("testpypi-dev.yml", "publish"),
    ("release.yml", "publish-testpypi"),
    ("release.yml", "publish-pypi"),
]
_BASH = ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c"]


def _jobs(workflow: str) -> dict:
    return yaml.safe_load((_WORKFLOWS / workflow).read_text(encoding="utf-8"))["jobs"]


def _dist(tmp_path: Path) -> Path:
    dist = tmp_path / "dist"
    dist.mkdir()
    for name in ("a.whl", "b.whl", "c.tar.gz"):
        (dist / name).write_text(name, encoding="utf-8")
    return dist


def _sums(tmp_path: Path) -> str:
    """What the build job hands on for the files in ``dist``."""
    (step,) = [s for s in _jobs("build-wheels.yml")["build"]["steps"] if s.get("id") == "sums"]
    output = tmp_path / "output"
    output.touch()
    subprocess.run(
        [*_BASH, step["run"]],
        cwd=tmp_path / step["working-directory"],
        env={"PATH": search_path(tmp_path / "tools"), "GITHUB_OUTPUT": str(output)},
        check=True,
    )
    first, *lines, last = output.read_text(encoding="utf-8").splitlines()
    assert first == f"sums<<{last}"
    return "\n".join(lines)


pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the steps are bash on Linux")


def test_the_build_hands_on_the_number_and_the_checksums(tmp_path: Path) -> None:
    sys.path.insert(0, str(_WORKFLOWS.parents[1] / "scripts"))
    import stamp_dev_version as stamp  # ty: ignore[unresolved-import]

    dist = _dist(tmp_path)
    expected = {path.name: stamp.sha256_file(path) for path in dist.iterdir()}
    assert stamp.parse_sums(_sums(tmp_path)) == expected

    text = (_WORKFLOWS / "build-wheels.yml").read_text(encoding="utf-8")
    outputs = yaml.safe_load(text)[True]["workflow_call"]["outputs"]
    assert {name: entry["value"] for name, entry in outputs.items()} == {
        "artifact_id": "${{ jobs.build.outputs.artifact_id }}",
        "sums": "${{ jobs.build.outputs.sums }}",
    }
    job = _jobs("build-wheels.yml")["build"]
    assert job["outputs"] == {
        "artifact_id": "${{ steps.upload.outputs.artifact-id }}",
        "sums": "${{ steps.sums.outputs.sums }}",
    }
    ids = [step.get("id") for step in job["steps"]]
    assert ids.index("sums") < ids.index("upload")
    assert "upload-artifact@" in job["steps"][ids.index("upload")]["uses"]


@pytest.mark.parametrize("workflow", sorted({workflow for workflow, _ in _UPLOADS}))
def test_every_job_takes_the_files_by_number(workflow: str) -> None:
    """A name can be given again later in the same run; a number cannot."""
    found = 0
    for name, job in _jobs(workflow).items():
        for step in job.get("steps", []):
            if "download-artifact@" not in step.get("uses", ""):
                continue
            found += 1
            assert set(step["with"]) == {"artifact-ids", "path"}, name
            source = re.fullmatch(
                r"\$\{\{ needs\.([a-z-]+)\.outputs\.artifact_id \}\}",
                step["with"]["artifact-ids"],
            )
            assert source, name
            assert source[1] in job["needs"], name
    assert found


@pytest.mark.parametrize(("workflow", "job"), _UPLOADS)
@pytest.mark.parametrize("change", ["none", "changed", "extra", "missing", "renamed", "no sums"])
def test_an_upload_job_compares_the_files_first(
    tmp_path: Path,
    workflow: str,
    job: str,
    change: str,
) -> None:
    dist = _dist(tmp_path)
    sums = _sums(tmp_path)
    match change:
        case "changed":
            (dist / "a.whl").write_text("other", encoding="utf-8")
        case "extra":
            (dist / "d.whl").write_text("d", encoding="utf-8")
        case "missing":
            (dist / "a.whl").unlink()
        case "renamed":
            (dist / "a.whl").rename(dist / "d.whl")
        case "no sums":
            sums = ""
    download, compare, *_, upload = _jobs(workflow)[job]["steps"]
    assert "download-artifact@" in download["uses"]
    assert "gh-action-pypi-publish@" in upload["uses"]
    assert compare["env"] == {"SUMS": "${{ needs.build.outputs.sums }}"}
    done = subprocess.run(
        [*_BASH, compare["run"]],
        cwd=tmp_path,
        env={"PATH": search_path(tmp_path / "tools"), "SUMS": sums},
        capture_output=True,
        text=True,
        check=False,
    )
    assert (done.returncode == 0) is (change == "none"), done.stdout + done.stderr


# --- the files and the commit ---------------------------------------------------------


@pytest.mark.parametrize("workflow", sorted({workflow for workflow, _ in _UPLOADS}))
def test_no_upload_without_the_comparison_with_the_commit(workflow: str) -> None:
    """Each upload job names the comparison itself, and nothing can switch the comparison off."""
    jobs = _jobs(workflow)
    job = jobs["compare"]
    assert "if" not in job
    assert "continue-on-error" not in str(job)
    assert all("if" not in step for step in job["steps"])
    for name, other in jobs.items():
        if any(
            "gh-action-pypi-publish@" in step.get("uses", "") for step in other.get("steps", [])
        ):
            assert "compare" in other["needs"], name


@pytest.mark.parametrize("workflow", sorted({workflow for workflow, _ in _UPLOADS}))
@pytest.mark.parametrize("change", ["none", "changed"])
def test_the_comparison_gets_the_files_and_the_stamp_of_the_build(
    tmp_path: Path,
    workflow: str,
    change: str,
) -> None:
    """The steps run in order: first the SHA-256 of the build, then the commit that is checked out."""
    jobs = _jobs(workflow)
    checkout, download, sums, compare, *summary = jobs["compare"]["steps"]
    assert "actions/checkout@" in checkout["uses"]
    assert ["GITHUB_STEP_SUMMARY" in step["run"] for step in summary] == [True] * len(summary)
    assert "with" not in checkout  # the commit the run is for, as in the build
    assert "download-artifact@" in download["uses"]
    stamped = jobs["build"]["with"]
    assert sums["env"] == {"SUMS": "${{ needs.build.outputs.sums }}"}
    assert compare["env"] == {
        key.upper(): stamped[key] for key in ("version", "source_commit") if key in stamped
    }

    dist = _dist(tmp_path)
    env = {"PATH": f"{tmp_path}:{search_path(tmp_path / 'tools')}", "SUMS": _sums(tmp_path)}
    env |= {"VERSION": "1.2a1", "SOURCE_COMMIT": "https://x"}
    if change == "changed":
        (dist / "a.whl").write_text("other", encoding="utf-8")
    (tmp_path / "python3").write_text('#!/bin/bash\nprintf "%s\\n" "$@" > call\n')
    (tmp_path / "python3").chmod(0o755)
    script = f"{sums['run']}\n{compare['run']}"
    done = subprocess.run([*_BASH, script], cwd=tmp_path, env=env, capture_output=True, check=False)
    assert (done.returncode == 0) is (change == "none")
    if change == "none":
        version = ["--version", "1.2a1"] if "version" in stamped else []
        assert (tmp_path / "call").read_text().splitlines() == [
            "scripts/dist_compare.py",
            "dist",
            "--commit",
            "HEAD",
            *version,
            "--source-commit",
            "https://x",
        ]


def test_the_build_changes_no_line_ending() -> None:
    """Git on the Windows runner writes CRLF otherwise, and the wheel would not have the committed bytes."""
    steps = _jobs("build-wheels.yml")["build-wheels"]["steps"]
    assert steps[0]["run"].split("\n")[:2] == [
        "git config --global core.autocrlf false",
        "git config --global core.eol lf",
    ]
    assert "actions/checkout@" in steps[1]["uses"]


def test_the_build_has_the_locked_maturin() -> None:
    """Another version writes other generated files, which the comparison would refuse."""
    lock = tomllib.loads((_WORKFLOWS.parents[1] / "uv.lock").read_text(encoding="utf-8"))
    (locked,) = [p["version"] for p in lock["package"] if p["name"] == "maturin"]
    jobs = _jobs("build-wheels.yml")
    versions = [
        step["with"].get("maturin-version")
        for name in ("build-wheels", "build-sdist")
        for step in jobs[name]["steps"]
        if "maturin-action@" in step.get("uses", "")
    ]
    assert versions == [f"v{locked}"] * 2


def test_only_linux_jobs_need_the_checksum_program() -> None:
    """macOS has no ``sha256sum``, so a step that runs there or on Windows must not call it."""
    found = set()
    for path in sorted(_WORKFLOWS.glob("*.yml")):
        for name, job in _jobs(path.name).items():
            if any("sha256sum" in step.get("run", "") for step in job.get("steps", [])):
                found.add((path.name, name))
                assert str(job["runs-on"]).startswith("ubuntu-"), (path.name, name)
    assert {*_UPLOADS, ("build-wheels.yml", "build")} <= found
