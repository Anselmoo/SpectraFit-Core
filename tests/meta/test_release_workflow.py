"""Release-workflow auth invariant + supply-chain hardening.

The PyPI publish path must use exactly ONE authentication method. We chose
**trusted publishing (OIDC)**: the job keeps ``permissions: id-token: write`` and
must NOT also pass ``password: ${{ secrets.PYPI_API_TOKEN }}`` — declaring both is
the bug this guard pins (the pypa publish action auto-detects OIDC only when no
password is supplied). Enforced as a workflow-lint test so a regression that
re-adds the token (or drops the OIDC permission) fails here.

Supply-chain hardening: every ``uses:`` in release.yml must be pinned to a
full 40-hex commit SHA, not a mutable version tag or branch ref.  A tag like
``@v4`` or ``@release/v1`` can be moved after the fact; in a job with
``id-token: write`` (OIDC trusted publishing) a compromised or moved tag runs
arbitrary code with access to the OIDC token.  Pinning to the immutable commit
SHA (with the human-readable tag in a trailing comment) is the GitHub-recommended
supply-chain practice.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import yaml

_WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "release.yml"
_BUILD_WORKFLOW = _WORKFLOW.with_name("build-wheels.yml")
_SMOKE_WORKFLOW = _WORKFLOW.with_name("wheel-smoke.yml")
_TAG_PUSH = "github.event_name == 'push' && startsWith(github.ref, 'refs/tags/v')"


def _load() -> dict:
    return yaml.safe_load(_WORKFLOW.read_text())


def _jobs() -> dict:
    return _load()["jobs"]


def _job(name: str) -> dict:
    jobs = _jobs()
    assert name in jobs, f"release.yml must define a {name} job"
    return jobs[name]


def _publish_job() -> dict:
    return _job("publish-pypi")


def test_pypi_publish_uses_trusted_publishing_oidc() -> None:
    """The publish job grants OIDC id-token write permission."""
    job = _publish_job()
    perms = job.get("permissions", {})
    assert perms.get("id-token") == "write", (
        "trusted publishing requires permissions.id-token: write on publish-pypi"
    )


def test_pypi_publish_does_not_also_pass_an_api_token() -> None:
    """With OIDC selected, no step may pass a PyPI API token (the two are mutually exclusive)."""
    job = _publish_job()
    offenders = [
        step.get("name", "<unnamed>")
        for step in job.get("steps", [])
        if "password" in (step.get("with") or {})
    ]
    assert not offenders, (
        "publish-pypi uses trusted publishing (OIDC) — remove the "
        f"`with: password: ...` from: {offenders}. Declaring both id-token and a "
        "PYPI_API_TOKEN is the auth double-declaration bug."
    )


# ---------------------------------------------------------------------------
# Supply-chain hardening: every uses: must be a 40-hex commit SHA
# ---------------------------------------------------------------------------

_SHA40_RE = re.compile(r"@[0-9a-f]{40}\b")


def _collect_uses(workflow_path: Path) -> list[str]:
    """Return every ``uses:`` value found in the workflow (all jobs, all steps)."""
    data = yaml.safe_load(workflow_path.read_text())
    found: list[str] = []
    # top-level uses (reusable workflow call)
    if "uses" in data:
        found.append(data["uses"])
    for job in (data.get("jobs") or {}).values():
        if "uses" in job:
            found.append(job["uses"])
        for step in job.get("steps") or []:
            if "uses" in step:
                found.append(step["uses"])
    return found


def test_all_uses_pinned_to_commit_sha() -> None:
    """Every ``uses:`` in release.yml, build-wheels.yml and wheel-smoke.yml is SHA-pinned.

    Mutable tags (``@v4``, ``@release/v1``) or branch refs can be moved after
    publication.  In a job that holds ``id-token: write`` (OIDC trusted
    publishing) a moved tag can run arbitrary code with access to the OIDC
    token.  Pin to the immutable commit SHA and record the human-readable
    version in a trailing comment.
    """
    uses_values = (
        _collect_uses(_WORKFLOW) + _collect_uses(_BUILD_WORKFLOW) + _collect_uses(_SMOKE_WORKFLOW)
    )
    # A local reusable workflow (./.github/workflows/...) is pinned by the repo itself.
    unpinned = [u for u in uses_values if not u.startswith("./") and not _SHA40_RE.search(u)]
    assert not unpinned, (
        "The following uses: lines in the release/build/smoke workflows are NOT pinned to a 40-hex "
        "commit SHA — replace each @tag with @<sha>  # tag:\n"
        + "\n".join(f"  {u}" for u in unpinned)
    )


# ---------------------------------------------------------------------------
# Trigger patterns: tag pushes (incl. rc/a/b pre-releases) + a tag-free
# workflow_dispatch build dry run.
# ---------------------------------------------------------------------------


def _triggers() -> dict:
    data = _load()
    # PyYAML (YAML 1.1) parses the unquoted `on:` key as the boolean True.
    assert True in data, "release.yml must define an `on:` trigger block"
    return data[True]


def test_trigger_is_semver_tag_push_and_workflow_dispatch() -> None:
    """The only triggers are `push: tags: v*.*.*` and `workflow_dispatch`."""
    triggers = _triggers()
    assert set(triggers) == {"push", "workflow_dispatch"}, (
        f"unexpected top-level triggers: {sorted(triggers)}"
    )
    assert triggers["push"] == {"tags": ["v*.*.*"]}, (
        "push trigger must be scoped to `tags: ['v*.*.*']` only"
    )


def test_tag_pattern_matches_prerelease_tags() -> None:
    """The `v*.*.*` glob must also match rc/a/b pre-release tags like v0.1.0rc1."""
    import fnmatch

    pattern = _triggers()["push"]["tags"][0]
    for tag in ("v0.1.0", "v1.2.3", "v0.1.0rc1", "v0.1.0a1", "v0.1.0b2"):
        assert fnmatch.fnmatch(tag, pattern), f"{tag!r} does not match {pattern!r}"


def test_workflow_dispatch_has_no_tag_input() -> None:
    """workflow_dispatch is the tag-free build dry run -- no `tag` input."""
    dispatch = _triggers()["workflow_dispatch"]
    assert not dispatch, (
        f"workflow_dispatch must take no inputs (tag-free build dry run), got: {dispatch}"
    )


# ---------------------------------------------------------------------------
# publish-testpypi: tag-push only.
# ---------------------------------------------------------------------------


def test_publish_testpypi_is_tag_push_only() -> None:
    job = _job("publish-testpypi")
    assert job.get("if") == _TAG_PUSH, (
        f"publish-testpypi must be gated on `{_TAG_PUSH}`, got: {job.get('if')!r}"
    )


def test_verify_testpypi_needs_publish_testpypi() -> None:
    job = _job("verify-testpypi")
    needs = job.get("needs")
    needs_set = {needs} if isinstance(needs, str) else set(needs or [])
    assert "publish-testpypi" in needs_set, (
        f"verify-testpypi must need publish-testpypi, got needs={needs!r}"
    )


# ---------------------------------------------------------------------------
# publish-pypi: pre-releases too, behind TestPyPI, its guard and the approval.
# ---------------------------------------------------------------------------


def test_publish_pypi_needs_verify_testpypi() -> None:
    assert "verify-testpypi" in _transitive_needs("publish-pypi")


def test_publish_pypi_takes_prereleases_and_waits_for_the_approval() -> None:
    """An alpha such as 0.2.0a1 goes to PyPI as well; the environment asks a person each time."""
    job = _publish_job()
    assert job["if"] == _TAG_PUSH
    assert job["environment"]["name"] == "pypi"
    others = {name: j.get("environment") for name, j in _jobs().items() if "environment" in j}
    assert set(others) == {"publish-testpypi", "publish-pypi"}


def test_no_development_version_reaches_pypi() -> None:
    """A check of its own, over the files themselves, directly before the upload."""
    assert "pypi-guard" in _needs(_publish_job())
    guard = _job("pypi-guard")
    assert "verify-testpypi" in _needs(guard)
    script = "\n".join(step.get("run", "") for step in guard["steps"])
    assert "release_check.py releasable dist" in script
    assert "release_check.py index" in script
    assert "--index pypi" in script
    assert "continue-on-error" not in _WORKFLOW.read_text()


@pytest.mark.parametrize(
    ("event", "ref", "uploads"),
    [
        ("push", "refs/tags/v0.2.0a1", True),
        ("push", "refs/heads/main", False),
        ("workflow_dispatch", "refs/tags/v0.2.0a1", False),
        ("workflow_dispatch", "refs/heads/main", False),
    ],
)
def test_a_start_by_hand_never_uploads(event: str, ref: str, uploads: bool) -> None:
    """Also not on a tag. Only the jobs that a dry run needs have no condition."""
    runs = {
        name
        for name, job in _jobs().items()
        if job.get("if", _TAG_PUSH) == _TAG_PUSH
        and ("if" not in job or (event == "push" and ref.startswith("refs/tags/v")))
    }
    dry = {"provenance", "build", "compare", "sbom"}
    assert runs == (set(_jobs()) if uploads else dry)


def _run_step(job: str, name: str, folder: Path, **env: str) -> subprocess.CompletedProcess[str]:
    """Run a step as GitHub does, with the programs of ``folder / "bin"`` in front."""
    (step,) = [s for s in _job(job)["steps"] if s.get("name") == name]
    path = f"{folder / 'bin'}{os.pathsep}{os.environ['PATH']}"
    return subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", step["run"]],
        cwd=folder,
        env={**os.environ, **env, "PATH": path},
        capture_output=True,
        text=True,
        check=False,
    )


_MOVED = "Refuse if the tag has moved since the build"
_HELD = "Refuse if PyPI has got a file from another build since"


@pytest.mark.parametrize("job", ["publish-testpypi", "publish-pypi", "github-release"])
@pytest.mark.parametrize("annotated", [True, False])
def test_a_moved_tag_stops_the_run(tmp_path: Path, job: str, annotated: bool) -> None:
    """The step runs against a repository on this machine, directly before what cannot be undone."""
    steps = _job(job)["steps"]
    names = [step.get("name") for step in steps]
    assert "if" not in steps[names.index(_MOVED)]
    assert steps[names.index(_MOVED)]["env"] == {
        "COMMIT": "${{ needs.provenance.outputs.commit }}",
        "TAG": "refs/tags/${{ github.ref_name }}",
    }
    repo = tmp_path / "owner" / "project"
    repo.mkdir(parents=True)

    def git(*args: str) -> str:
        identity = ("-c", "user.name=t", "-c", "user.email=t@example.invalid")
        done = subprocess.run(
            ["git", *identity, "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false", *args],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
        )
        return done.stdout.strip()

    def tag() -> None:
        git("tag", "-f", *(["-a", "-m", "release"] if annotated else []), "v1.2.0a1")

    def passes(commit: str) -> bool:
        env = {"GITHUB_SERVER_URL": tmp_path.as_uri(), "GITHUB_REPOSITORY": "owner/project"}
        ref = "refs/tags/v1.2.0a1"
        return _run_step(job, _MOVED, tmp_path, COMMIT=commit, TAG=ref, **env).returncode == 0

    git("init", "-q")
    git("commit", "-q", "--allow-empty", "-m", "one")
    built = git("rev-parse", "HEAD")
    assert not passes(built), "no tag"
    tag()
    assert passes(built)
    assert not passes("")
    git("commit", "-q", "--allow-empty", "-m", "two")
    tag()
    assert not passes(built)
    git("tag", "-d", "v1.2.0a1")
    assert not passes(built)


@pytest.mark.parametrize(
    ("status", "held", "passes"),
    [
        ("404", None, True),
        ("200", {}, True),
        ("200", {"a.whl": "a" * 64}, True),
        ("200", {"a.whl": "a" * 64, "b.whl": "b" * 64}, True),
        ("200", {"a.whl": "c" * 64}, False),
        ("200", {"a.whl": "a" * 64, "other.whl": "b" * 64}, False),
        ("200", None, False),
        ("503", None, False),
        ("000", None, False),
    ],
)
def test_pypi_is_compared_again_after_the_approval(
    tmp_path: Path,
    status: str,
    held: dict[str, str] | None,
    passes: bool,
) -> None:
    """The guard ran before the approval, and skip-existing keeps silent about another file."""
    names = [step.get("name") for step in _publish_job()["steps"]]
    assert names[-3:] == [_MOVED, _HELD, "Publish to PyPI"]
    (tmp_path / "bin").mkdir()
    (tmp_path / "SHA256SUMS").write_text(f"{'a' * 64}  a.whl\n{'b' * 64}  b.whl\n")
    urls = [{"filename": n, "digests": {"sha256": d}} for n, d in (held or {}).items()]
    answer = "no JSON" if held is None else json.dumps({"urls": urls})
    (tmp_path / "answer").write_text(answer)
    curl = tmp_path / "bin" / "curl"
    curl.write_text(f'#!/bin/sh\necho "$*" > asked\ncp answer held.json\nprintf {status}\n')
    curl.chmod(0o755)
    done = _run_step("publish-pypi", _HELD, tmp_path, VERSION="1.2.0a1")
    assert (done.returncode == 0) is passes, done.stdout + done.stderr
    assert "https://pypi.org/pypi/spectrafit-core/1.2.0a1/json" in (tmp_path / "asked").read_text()


def test_the_reviewer_of_pypi_is_looked_up_before_the_upload() -> None:
    """GitHub creates a missing environment without a reviewer; the token of the run may read it."""
    guard = _job("pypi-guard")
    assert guard["permissions"] == {"contents": "read", "actions": "read"}
    (step,) = [s for s in guard["steps"] if "release_check.py approval" in s.get("run", "")]
    assert step["run"].split()[-1] == _publish_job()["environment"]["name"]
    assert step["env"] == {"GITHUB_TOKEN": "${{ github.token }}"}


def test_only_the_upload_jobs_can_identify_themselves_to_an_index() -> None:
    """``attest`` needs the same right for its signature; it runs no code of the repository."""
    assert _load()["permissions"] == {"contents": "read"}
    holders = {
        name for name, job in _jobs().items() if "id-token" in (job.get("permissions") or {})
    }
    assert holders == {"attest", "publish-testpypi", "publish-pypi"}
    for name in holders:
        for step in _job(name)["steps"]:
            assert "actions/checkout" not in step.get("uses", ""), name
            assert "scripts/" not in step.get("run", ""), name
    writers = {
        n for n, j in _jobs().items() if (j.get("permissions") or {}).get("contents") == "write"
    }
    assert writers == {"github-release"}


def test_a_tag_is_checked_before_anything_is_built() -> None:
    """The tag has to be on main, with the version of the source files."""
    job = _job("provenance")
    checkout, check, commit, tested, read = job["steps"]
    assert checkout["with"] == {"fetch-depth": 0}
    assert check["if"] == "startsWith(github.ref, 'refs/tags/v')", "also in a start by hand"
    assert "release_check.py tag" in check["run"]
    assert "--main origin/main" in check["run"]
    assert "git rev-parse HEAD" in commit["run"]
    assert tested["if"] == check["if"], "a tag needs the full pipeline on GitLab"
    assert tested["run"] == 'python3 scripts/release_check.py pipeline "$COMMIT"'
    assert tested["env"]["COMMIT"] == "${{ steps.commit.outputs.commit }}"
    assert job["permissions"] == {"contents": "read", "statuses": "read"}
    assert not any("continue-on-error" in step for step in job["steps"])
    assert read["id"] == "read"
    for name in set(_jobs()) - {"provenance"}:
        assert "provenance" in _transitive_needs(name), name


@pytest.mark.parametrize(
    ("before", "upload", "after", "index"),
    [
        ("testpypi-state", "publish-testpypi", "verify-testpypi", "testpypi"),
        ("pypi-guard", "publish-pypi", "verify-pypi", "pypi"),
    ],
)
def test_each_index_is_compared_before_and_after_the_upload(
    before: str,
    upload: str,
    after: str,
    index: str,
) -> None:
    assert before in _needs(_job(upload))
    assert upload in _needs(_job(after))
    step = _job(upload)["steps"][-1]
    assert step["if"] == f"needs.{before}.outputs.upload == 'true'"
    assert step["with"]["skip-existing"] is True
    run = {
        name: "\n".join(s.get("run", "") for s in _job(name)["steps"]) for name in (before, after)
    }
    assert f"--index {index} >>" in run[before]
    assert f"--index {index} --complete" in run[after]


@pytest.mark.parametrize(
    ("job", "host"),
    [("verify-testpypi", "test.pypi.org"), ("verify-pypi", "pypi.org")],
)
def test_the_package_comes_from_one_index_alone(job: str, host: str) -> None:
    """With both at once a stranger could serve a missing dependency from TestPyPI."""
    text = "\n".join(line.split("#", 1)[0] for line in _WORKFLOW.read_text().splitlines())
    assert "extra-index-url" not in text
    (step,) = [s for s in _job(job)["steps"] if "pip download" in s.get("run", "")]
    script = step["run"]
    assert "--no-deps" in script
    assert "--only-binary :all:" in script
    assert f"--index-url https://{host}/simple/" in script
    assert script.count("index-url") == 1
    # The dependencies come with the checked file, from the default index.
    assert script.index("pip download") < script.index("verify-sums") < script.index("pip install")
    assert 'pip install "$wheel"' in script


def test_no_publish_pypi_opt_in_variable_anywhere() -> None:
    """The old `vars.PUBLISH_PYPI` opt-in gate must be gone entirely."""
    text = _WORKFLOW.read_text()
    assert "PUBLISH_PYPI" not in text, (
        "release.yml still references the removed PUBLISH_PYPI opt-in variable"
    )


# ---------------------------------------------------------------------------
# github-release: last, for every version, with the prerelease mark of the version.
# ---------------------------------------------------------------------------


def test_github_release_needs_publish_pypi_and_verify_testpypi() -> None:
    needs = _transitive_needs("github-release")
    assert {"publish-pypi", "verify-testpypi"} <= needs


def test_github_release_comes_after_pypi_for_prereleases_too() -> None:
    """No job of the way is skipped for a pre-release, so nothing but success lets it run.

    A status function in the condition would replace the implicit ``success()`` and could make a
    release of a cancelled or failed run.
    """
    job = _job("github-release")
    assert "verify-pypi" in _needs(job)
    assert job["if"] == _TAG_PUSH
    for name in _transitive_needs("github-release"):
        assert "is_prerelease" not in str(_job(name).get("if")), name


def test_github_release_prerelease_comes_from_version_guard() -> None:
    job = _job("github-release")
    steps = job.get("steps") or []
    release_steps = [s for s in steps if "action-gh-release" in s.get("uses", "")]
    assert release_steps, "github-release must have a softprops/action-gh-release step"
    prerelease = (release_steps[0].get("with") or {}).get("prerelease")
    assert prerelease == "${{ needs.version-guard.outputs.is_prerelease }}", (
        f"prerelease must be version-guard's is_prerelease output, got: {prerelease!r}"
    )
    assert "version-guard" in _needs(job)


def test_github_release_generates_notes_and_attaches_dist_and_sbom() -> None:
    job = _job("github-release")
    steps = job.get("steps") or []
    release_steps = [s for s in steps if "action-gh-release" in s.get("uses", "")]
    assert release_steps
    with_ = release_steps[0].get("with") or {}
    assert with_.get("generate_release_notes") is True
    files = with_.get("files") or ""
    assert "dist/*" in files
    assert "sbom.spdx.json" in files


# ---------------------------------------------------------------------------
# version-guard: every upload waits for "artifact metadata == tag".
# ---------------------------------------------------------------------------

_UPLOAD_JOBS = ("attest", "pypi-guard", "publish-testpypi", "publish-pypi", "github-release")


def _needs(job: dict) -> set[str]:
    needs = job.get("needs")
    return {needs} if isinstance(needs, str) else set(needs or [])


def _transitive_needs(name: str) -> set[str]:
    jobs = _jobs()
    seen: set[str] = set()
    stack = [name]
    while stack:
        for dep in _needs(jobs[stack.pop()]):
            if dep not in seen:
                seen.add(dep)
                stack.append(dep)
    return seen


def test_version_guard_needs_build_and_exports_outputs() -> None:
    job = _job("version-guard")
    assert "build" in _needs(job)
    outputs = job.get("outputs") or {}
    assert set(outputs) >= {"version", "is_prerelease"}, outputs


def test_every_upload_job_depends_on_version_guard() -> None:
    missing = [name for name in _UPLOAD_JOBS if "version-guard" not in _transitive_needs(name)]
    assert not missing, f"upload jobs not (transitively) behind version-guard: {missing}"


def test_no_tag_text_prerelease_logic_left() -> None:
    """Pre-release detection lives in version-guard (packaging), not in contains() on the tag."""
    text = _WORKFLOW.read_text()
    assert "contains(" not in text, (
        "release.yml still decides pre-release status with contains(); use "
        "needs.version-guard.outputs.is_prerelease instead"
    )


def _guard_script() -> str:
    steps = _job("version-guard").get("steps") or []
    (step,) = [s for s in steps if s.get("id") == "guard"]
    assert step.get("shell") == "python"
    return step["run"]


def _write_dists(dist: Path, wheel_versions: list[str], sdist_version: str) -> None:
    import io
    import tarfile
    import zipfile

    dist.mkdir()
    for i, version in enumerate(wheel_versions):
        with zipfile.ZipFile(dist / f"spectrafit_core-0-cp313-plat{i}.whl", "w") as zf:
            zf.writestr(
                f"spectrafit_core-{version}.dist-info/METADATA",
                f"Metadata-Version: 2.4\nName: spectrafit-core\nVersion: {version}\n",
            )
    payload = f"Metadata-Version: 2.4\nName: spectrafit-core\nVersion: {sdist_version}\n".encode()
    with tarfile.open(dist / "spectrafit_core-0.tar.gz", "w:gz") as tf:
        info = tarfile.TarInfo(f"spectrafit_core-{sdist_version}/PKG-INFO")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))


def _run_guard(tmp_path: Path, tag: str) -> tuple[int, str, str]:
    import os
    import subprocess
    import sys

    out = tmp_path / "github_output"
    out.touch()
    env = {**os.environ, "EXPECTED_TAG": tag, "GITHUB_OUTPUT": str(out)}
    proc = subprocess.run(
        [sys.executable, "-c", _guard_script()],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode, proc.stdout + proc.stderr, out.read_text()


def test_version_guard_accepts_matching_prerelease(tmp_path: Path) -> None:
    _write_dists(tmp_path / "dist", ["0.1.0rc1", "0.1.0rc1", "0.1.0rc1"], "0.1.0rc1")
    code, log, outputs = _run_guard(tmp_path, "v0.1.0rc1")
    assert code == 0, log
    assert "version=0.1.0rc1" in outputs
    assert "is_prerelease=true" in outputs


def test_version_guard_accepts_the_first_alpha(tmp_path: Path) -> None:
    _write_dists(tmp_path / "dist", ["0.2.0a1", "0.2.0a1"], "0.2.0a1")
    code, log, outputs = _run_guard(tmp_path, "v0.2.0a1")
    assert code == 0, log
    assert outputs.splitlines() == ["version=0.2.0a1", "is_prerelease=true"]


def test_version_guard_marks_final_release(tmp_path: Path) -> None:
    _write_dists(tmp_path / "dist", ["0.1.0", "0.1.0"], "0.1.0")
    code, log, outputs = _run_guard(tmp_path, "v0.1.0")
    assert code == 0, log
    assert "is_prerelease=false" in outputs


def test_version_guard_rejects_tag_ahead_of_bump(tmp_path: Path) -> None:
    """Tagging v0.1.0rc1 on a tree still at 0.1.0 must stop before any upload."""
    _write_dists(tmp_path / "dist", ["0.1.0", "0.1.0", "0.1.0"], "0.1.0")
    code, log, outputs = _run_guard(tmp_path, "v0.1.0rc1")
    assert code != 0
    assert "0.1.0rc1" in log
    assert outputs == ""


def test_version_guard_rejects_one_divergent_artifact(tmp_path: Path) -> None:
    _write_dists(tmp_path / "dist", ["0.1.0rc1", "0.1.0rc2"], "0.1.0rc1")
    code, log, _ = _run_guard(tmp_path, "v0.1.0rc1")
    assert code != 0
    assert "0.1.0rc2" in log


# ---------------------------------------------------------------------------
# Wheel build: every supported CPython on every platform.
# ---------------------------------------------------------------------------


def _build_job(name: str) -> dict:
    jobs = yaml.safe_load(_BUILD_WORKFLOW.read_text())["jobs"]
    assert name in jobs, f"build-wheels.yml must define a {name} job"
    return jobs[name]


def _build_wheels_step() -> dict:
    steps = _build_job("build-wheels").get("steps") or []
    (step,) = [s for s in steps if "maturin-action" in s.get("uses", "")]
    return step


def test_linux_wheels_build_in_manylinux_2_28_without_a_fortran_toolchain() -> None:
    """The Linux wheels build in manylinux_2_28 with no Fortran, CMake or LAPACK install."""
    with_ = _build_wheels_step().get("with") or {}
    assert str(with_.get("manylinux")) == "2_28", with_.get("manylinux")
    script = with_.get("before-script-linux") or ""
    for tool in ("gfortran", "cmake", "lapack", "openblas"):
        assert tool not in script.lower(), script


def test_every_wheel_leg_builds_one_abi3_wheel_with_the_oldest_python() -> None:
    include = _build_job("build-wheels")["strategy"]["matrix"]["include"]
    assert {leg["os"] for leg in include} == {
        "ubuntu-latest",
        "ubuntu-24.04-arm",
        "macos-latest",
        "windows-latest",
    }
    # One interpreter per leg: the stable ABI of 3.13 serves every later version.
    assert {leg["interpreters"] for leg in include} == {"-i python3.13"}
    args = (_build_wheels_step().get("with") or {}).get("args", "")
    assert "${{ matrix.interpreters }}" in args, args


def test_every_wheel_runs_before_it_leaves_the_build_job() -> None:
    """A wheel that imports can still crash in a fit; nothing may be uploaded before a run."""
    steps = _build_job("build-wheels")["steps"]
    runs = [i for i, s in enumerate(steps) if "stamp_dev_version.py smoke dist" in s.get("run", "")]
    built = steps.index(_build_wheels_step())
    (uploaded,) = [i for i, s in enumerate(steps) if "upload-artifact" in s.get("uses", "")]
    (run,) = runs
    assert built < run < uploaded
    # The one leg whose wheel cannot run where it is built: Intel macOS, on an arm64 runner.
    assert steps[run]["if"] == "matrix.target != 'x86_64-apple-darwin'"
    legs = _build_job("build-wheels")["strategy"]["matrix"]["include"]
    (skipped,) = [leg for leg in legs if leg["target"] == "x86_64-apple-darwin"]
    assert skipped["os"] == "macos-latest"
    assert "for python in 3.13 3.14" in steps[run]["run"]


def test_release_candidate_wheel_runs_before_its_upload() -> None:
    script = (_WORKFLOW.parents[2] / "scripts/rc_wheel_publish.sh").read_text(encoding="utf-8")
    body = script[script.index("\nmain() {") :]
    assert body.index("  build_wheel\n") < body.index("  smoke_wheel\n") < body.index("  upload\n")
    assert "stamp_dev_version.py smoke" in script


@pytest.mark.parametrize("job", ["verify-testpypi", "verify-pypi"])
def test_verify_testpypi_covers_every_os_and_python(job: str) -> None:
    matrix = _job(job)["strategy"]["matrix"]
    assert set(matrix["os"]) == {"ubuntu-latest", "macos-latest", "windows-latest"}
    assert set(matrix["python-version"]) == {"3.13", "3.14"}


def test_release_builds_through_the_shared_build_workflow() -> None:
    """release.yml and wheel-smoke.yml publish/test the very same build."""
    assert _job("build").get("uses") == "./.github/workflows/build-wheels.yml"
    smoke = yaml.safe_load(_SMOKE_WORKFLOW.read_text())
    assert smoke["jobs"]["build"]["uses"] == "./.github/workflows/build-wheels.yml"
    assert True in yaml.safe_load(_BUILD_WORKFLOW.read_text())  # `on:` parses as True
    assert "workflow_call" in yaml.safe_load(_BUILD_WORKFLOW.read_text())[True]


def test_wheel_smoke_compares_as_the_release_does() -> None:
    """A difference that the comparison does not know shows before the tag, on the same files."""
    workflow = yaml.safe_load(_SMOKE_WORKFLOW.read_text())
    call = "python3 scripts/dist_compare.py dist --commit HEAD"
    steps = workflow["jobs"]["compare"]["steps"]
    assert steps[-1]["run"] == call
    assert call in "\n".join(s.get("run", "") for s in _job("compare")["steps"])
    fetch = {"artifact-ids": "${{ needs.build.outputs.artifact_id }}", "path": "dist/"}
    assert steps[1]["with"] == fetch
    for event in ("pull_request", "push"):
        assert "scripts/dist_compare.py" in workflow[True][event]["paths"]


def test_wheel_smoke_compiles_the_sdist_without_the_checkout() -> None:
    steps = yaml.safe_load(_SMOKE_WORKFLOW.read_text())["jobs"]["sdist"]["steps"]
    assert not any("actions/checkout" in s.get("uses", "") for s in steps)
    (install,) = [s["run"] for s in steps if "pip install" in s.get("run", "")]
    assert install.endswith(".tar.gz")


def test_wheel_smoke_installs_every_wheel_outside_the_checkout() -> None:
    jobs = yaml.safe_load(_SMOKE_WORKFLOW.read_text())["jobs"]
    linux = jobs["smoke-linux"]
    assert str(linux["container"]).startswith("python:")
    assert set(linux["strategy"]["matrix"]["python"]) == {"3.13", "3.14"}
    native = jobs["smoke-native"]["strategy"]["matrix"]
    assert set(native["os"]) == {"macos-latest", "windows-latest"}
    assert set(native["python"]) == {"3.13", "3.14"}
    for job in (linux, jobs["smoke-native"]):
        steps = job["steps"]
        # No checkout: the wheel must work without the repository next to it.
        assert not any("actions/checkout" in s.get("uses", "") for s in steps)
        assert any("r_squared > 0.99" in s.get("run", "") for s in steps)


@pytest.mark.skipif(sys.platform == "win32", reason="the step is a bash script")
@pytest.mark.parametrize(
    ("held", "passes"),
    [
        ({"arm64": "arm64", "x86_64": "x86_64"}, True),
        ({"arm64": "arm64", "x86_64": "arm64"}, False),
        ({"arm64": "arm64"}, False),
        ({"x86_64": "x86_64"}, False),
    ],
)
def test_wheel_smoke_checks_the_architecture_of_both_macos_wheels(
    tmp_path: Path,
    held: dict[str, str],
    passes: bool,
) -> None:
    """The step runs here on made-up wheels, with a ``lipo`` that prints the content."""
    job = yaml.safe_load(_SMOKE_WORKFLOW.read_text())["jobs"]["smoke-native"]
    (step,) = [s for s in job["steps"] if "lipo -archs" in s.get("run", "")]
    assert step["if"] == "runner.os == 'macOS'"
    dist = tmp_path / "dist"
    tools = tmp_path / "bin"
    dist.mkdir()
    tools.mkdir()
    for name, arch in held.items():
        wheel = dist / f"spectrafit_core-1.0-cp313-abi3-macosx_11_0_{name}.whl"
        with zipfile.ZipFile(wheel, "w") as archive:
            archive.writestr("spectrafit_core/_core.abi3.so", arch)
    (tools / "lipo").write_text('#!/bin/sh\ncat "$2"\n')
    (tools / "lipo").chmod(0o755)
    (tools / "python").symlink_to(sys.executable)
    env = {
        "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}",
        "DIST": str(dist),
        "RUNNER_TEMP": str(tmp_path),
    }
    # GitHub runs `shell: bash` with these options.
    command = ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", step["run"]]
    done = subprocess.run(command, env=env, capture_output=True, text=True, check=False)
    assert (done.returncode == 0) is passes, done.stdout + done.stderr


def test_release_wheels_are_stamped_through_the_build_inputs() -> None:
    build = _job("build")
    assert build["needs"] == "provenance"
    assert build["with"] == {
        "core_sha": "${{ needs.provenance.outputs.core_sha }}",
        "source_commit": "${{ needs.provenance.outputs.source_commit }}",
    }
    step = "\n".join(s.get("run", "") for s in _job("provenance")["steps"])
    assert "refs/tags/v*) optional=()" in step


def test_build_inputs_are_optional_and_reach_the_container() -> None:
    inputs = yaml.safe_load(_BUILD_WORKFLOW.read_text())[True]["workflow_call"]["inputs"]
    assert {n: i["default"] for n, i in inputs.items()} == {
        "version": "",
        "core_sha": "",
        "source_commit": "",
    }
    assert _build_wheels_step()["with"]["docker-options"] == (
        "-e SPECTRAFIT_CORE_SHA -e SOURCE_DATE_EPOCH"
    )
    for name in ("build-wheels", "build-sdist"):
        steps = _build_job(name)["steps"]
        (stamp,) = [s for s in steps if s.get("name") == "Stamp provenance"]
        assert "inputs.core_sha != ''" in stamp["if"]
        (epoch,) = [s for s in steps if "SOURCE_DATE_EPOCH=" in s.get("run", "")]
        assert steps.index(epoch) < steps.index(stamp)
        assert "git log -1 --format=%ct" in epoch["run"]
    # Exported only when set: an empty value would compile as "" instead of "unknown".
    wheels = "\n".join(s.get("run", "") for s in _build_job("build-wheels")["steps"])
    assert 'if [ -n "$CORE_SHA" ]; then echo "SPECTRAFIT_CORE_SHA=' in wheels


def test_no_leg_searches_the_runner_for_interpreters() -> None:
    assert "--find-interpreter" not in _BUILD_WORKFLOW.read_text().split("jobs:")[1]
