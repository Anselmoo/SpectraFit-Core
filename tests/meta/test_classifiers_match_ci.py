"""The classifiers name the CPython versions on which CI tests the abi3 wheel."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import yaml

_ROOT = Path(__file__).resolve().parents[2]


class _GitlabLoader(yaml.SafeLoader):
    """Read a GitLab CI file; ``!reference`` is kept as the list it names."""


_GitlabLoader.add_constructor(
    "!reference",
    lambda loader, node: loader.construct_sequence(node),
)


def _job() -> dict:
    text = (_ROOT / ".gitlab/50-build.yml").read_text(encoding="utf-8")
    jobs = yaml.load(text, Loader=_GitlabLoader)
    return jobs["test:wheel-abi3"]


def _classified() -> set[str]:
    project = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    matches = (
        re.fullmatch(r"Programming Language :: Python :: (3\.\d+)", item)
        for item in project["classifiers"]
    )
    return {match[1] for match in matches if match}


def test_the_classifiers_are_the_versions_of_the_wheel_test() -> None:
    assert _classified() == set(_job()["variables"]["ABI3_PYTHONS"].split())


def test_the_job_builds_the_wheel_and_tests_it_in_fresh_environments() -> None:
    job = _job()
    script = "\n".join(job["script"])
    assert "maturin build --release --locked --out dist" in script
    assert "bash scripts/test_abi3_wheel.sh dist" in script
    assert "allow_failure" not in job
    runner = (_ROOT / "scripts/test_abi3_wheel.sh").read_text(encoding="utf-8")
    assert "tests/parity" in runner
    assert 'rm -rf "$tree/python/spectrafit_core"' in runner
