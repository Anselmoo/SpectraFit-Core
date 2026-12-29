"""The check before an upload uses the same twine as the upload itself.

An older twine refuses metadata that a newer one accepts. A check with the newest twine would then
pass, and the upload of the same files would fail after the tag is set.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
ACTION = "pypa/gh-action-pypi-publish"

INSIDE = {"dc37677b2e1c63e2034f94d8a5b11f265b73ba33": {"twine": "7.0.0", "packaging": "26.2"}}
"""What ``requirements/runtime.txt`` of the action pins, for the commit that the workflows use.

A new commit of the action needs a new entry here, read from that file, and the same versions in
``build-wheels.yml``.
"""


def _uploads() -> list[tuple[str, dict, dict]]:
    """The workflow, the job and the step of every upload."""
    return [
        (path.name, job, step)
        for path in sorted(WORKFLOWS.glob("*.yml"))
        for job in yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"].values()
        for step in job.get("steps", [])
        if str(step.get("uses", "")).startswith(ACTION)
    ]


def test_every_upload_uses_a_commit_whose_tools_are_known() -> None:
    uploads = _uploads()
    assert [name for name, _, _ in uploads] == ["release.yml", "release.yml", "testpypi-dev.yml"]
    assert {step["uses"].split("@")[1] for _, _, step in uploads} == set(INSIDE)


def test_the_check_before_the_upload_uses_the_same_versions() -> None:
    text = (WORKFLOWS / "build-wheels.yml").read_text(encoding="utf-8")
    checks = re.findall(r"run: (uvx .*twine check.*)", text)
    assert len(checks) == 1
    assert "--strict" in checks[0].split()
    for tools in INSIDE.values():
        assert dict(re.findall(r"(twine|packaging)==([\d.]+)", checks[0])) == tools


def test_a_refused_upload_fails_the_run() -> None:
    for name, job, step in _uploads():
        assert "continue-on-error" not in job, name
        assert "continue-on-error" not in step, name
        assert step.get("with", {}).get("verify-metadata", True) is True, name
