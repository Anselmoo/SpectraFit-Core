"""The benchmark is left out only for merge requests that cannot change its numbers."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from tests.meta.test_develop_pytest_junit import _load_config

ROOT = Path(__file__).resolve().parents[2]
JOBS = ("build:report_html", "build:report_html:solo", "build:report_html:bundle")
QUICK = {"lint:python", "lint:rust", "test:rust"}

CONFIG = _load_config()
RULES = CONFIG[".rules_benchmark"]["rules"]


def _paths() -> list[str]:
    (rule,) = [rule for rule in RULES if "changes" in rule]
    return rule["changes"]


def _starts(changed: str) -> bool:
    return any(
        changed.startswith(path.removesuffix("**/*")) if path.endswith("**/*") else changed == path
        for path in _paths()
    )


def test_only_the_merge_request_rule_looks_at_the_files() -> None:
    without = [{key: rule[key] for key in rule if key != "changes"} for rule in RULES]
    assert without == CONFIG[".rules_full_only"]["rules"]
    (rule,) = [rule for rule in RULES if "changes" in rule]
    assert rule["if"] == '$CI_PIPELINE_SOURCE == "merge_request_event"'


@pytest.mark.parametrize("name", JOBS)
def test_the_jobs_of_the_benchmark_use_the_rule(name: str) -> None:
    assert CONFIG[name]["rules"].path == (".rules_benchmark", "rules")


@pytest.mark.parametrize("name", JOBS[:2])
def test_the_long_runs_wait_for_the_quick_tests(name: str) -> None:
    needs = {need["job"]: need for need in CONFIG[name]["needs"]}
    assert needs.keys() >= QUICK
    assert not any(needs[job].get("optional") for job in QUICK)


@pytest.mark.parametrize(
    ("changed", "starts"),
    [
        ("crates/spectrafit-solver/src/dispatch.rs", True),
        ("python/oracles/engine.py", True),
        ("web/vite.config.ts", True),
        ("uv.lock", True),
        ("tests/audit/test_nist_validation.py", True),
        ("docs/index.md", False),
        ("CHANGELOG.md", False),
        ("CITATION.cff", False),
        ("scripts/check_vendored_assets.py", False),
        ("tests/meta/test_benchmark_rules.py", False),
    ],
)
def test_what_starts_the_benchmark(changed: str, starts: bool) -> None:
    assert _starts(changed) is starts


def test_every_path_of_the_rule_exists() -> None:
    tracked = subprocess.run(
        ["git", "ls-files"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    unused = [
        path
        for path in _paths()
        if not any(f.startswith(path.removesuffix("**/*")) for f in tracked)
    ]
    assert not unused, unused
