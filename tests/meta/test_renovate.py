"""Renovate is the one update bot, and its PRs cannot become a review bypass.

* Renovate replaced Dependabot for every ecosystem, including the GitLab CI
  image: each ``ARG *_VERSION`` in ``.gitlab/docker/Dockerfile.ci`` carries a
  ``# renovate:`` annotation (``customManagers:dockerfileVersions``).
* Bot PRs skip the paid Claude review only when the bot itself opened them
  from a branch of this repository -- a fork branch named ``renovate/...``
  must still be reviewed.
"""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml

_ROOT = Path(__file__).resolve().parents[2]
_CONFIG = _ROOT / ".github" / "renovate.json"
_DOCKERFILE = _ROOT / ".gitlab" / "docker" / "Dockerfile.ci"


def test_renovate_is_the_only_update_bot() -> None:
    config = json.loads(_CONFIG.read_text())
    assert "helpers:pinGitHubActionDigests" in config["extends"]
    assert "customManagers:dockerfileVersions" in config["extends"]
    assert config["vulnerabilityAlerts"]["enabled"] is True
    assert not (_ROOT / ".github" / "dependabot.yml").exists()


def test_every_image_version_arg_is_annotated_for_renovate() -> None:
    lines = _DOCKERFILE.read_text().splitlines()
    header = lines[: next(i for i, line in enumerate(lines) if line.startswith("FROM "))]
    for i, line in enumerate(header):
        if re.match(r"ARG \w+_VERSION=", line):
            assert header[i - 1].startswith("# renovate: datasource="), f"unannotated: {line}"


def test_bot_review_skip_requires_the_bot_author_and_a_same_repo_branch() -> None:
    text = (_ROOT / ".github" / "workflows" / "claude-code-review.yml").read_text()
    for bot in ("renovate[bot]", "dependabot[bot]"):
        assert f"github.event.pull_request.user.login == '{bot}'" in text
    assert text.count("github.event.pull_request.head.repo.full_name == github.repository") >= 3


def test_sha_pinned_image_downloads_are_checked_on_github() -> None:
    workflow = yaml.safe_load((_ROOT / ".github" / "workflows" / "docker-pins.yml").read_text())
    assert ".gitlab/docker/Dockerfile.ci" in workflow[True]["pull_request"]["paths"]
    script = workflow["jobs"]["sha256"]["steps"][1]["run"]
    for arg in ("LLVM_COV_SHA256", "LYCHEE_SHA256"):
        assert arg in script


def _rule(name: str) -> dict[str, Any]:
    """The one package rule that limits or switches off the updates of ``name``."""
    rules = [
        rule
        for rule in json.loads(_CONFIG.read_text())["packageRules"]
        if name in rule.get("matchPackageNames", []) + rule.get("matchDepNames", [])
        and ("allowedVersions" in rule or "enabled" in rule)
    ]
    assert len(rules) == 1, name
    return rules[0]


def _version(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split("."))


@pytest.mark.parametrize("name", ["nalgebra", "diffsol"])
def test_a_held_back_crate_is_locked_below_the_limit(name: str) -> None:
    """One copy of nalgebra: a crate that asks for a newer one has to wait for the others."""
    limit = _rule(name)["allowedVersions"].removeprefix("<")
    lock = tomllib.loads((_ROOT / "Cargo.lock").read_text())
    locked = [p["version"] for p in lock["package"] if p["name"] == name]
    assert len(locked) == 1, locked
    assert _version(locked[0]) < _version(limit)


def test_typescript_is_held_back_for_the_generator_of_the_contract_types_only() -> None:
    rule = _rule("typescript")
    assert rule["matchFileNames"] == ["web/package.json"]
    # By the name of the dependency: the alias @typescript/native is the same package.
    assert "matchPackageNames" not in rule
    lock = json.loads((_ROOT / "web" / "package-lock.json").read_text())["packages"]
    held = lock["node_modules/typescript"]["version"]
    assert _version(held) < _version(rule["allowedVersions"].removeprefix("<"))
    assert lock["node_modules/openapi-typescript"]["peerDependencies"]["typescript"] == "^5.x"


def test_the_development_python_is_the_oldest_supported_one() -> None:
    project = tomllib.loads((_ROOT / "pyproject.toml").read_text())["project"]
    oldest = project["requires-python"].removeprefix(">=")
    assert (_ROOT / ".python-version").read_text().strip() == oldest
    major, minor = _version(oldest)[:2]
    assert _rule("python")["allowedVersions"] == f"<{major}.{minor + 1}"


def test_cargo_llvm_cov_has_one_version_and_one_updater() -> None:
    """The workflow and the image move together, so only the custom manager may change them."""
    rule = _rule("cargo-llvm-cov")
    assert rule["matchManagers"] == ["github-actions"]
    assert rule["enabled"] is False
    image = re.search(r"^ARG LLVM_COV_VERSION=v(\S+)$", _DOCKERFILE.read_text(), re.MULTILINE)
    assert image is not None
    workflow = (_ROOT / ".github" / "workflows" / "ci.yml").read_text()
    assert re.findall(r"tool: cargo-llvm-cov@(\S+)", workflow) == [image[1]]


def test_the_rolling_rust_toolchain_is_not_pinned_by_the_bot() -> None:
    assert _rule("dtolnay/rust-toolchain")["enabled"] is False


def test_setup_uv_names_its_full_version() -> None:
    """The action has no tag for a major version, so with ``# v10`` no update is found."""
    for path in (_ROOT / ".github" / "workflows").glob("*.yml"):
        for comment in re.findall(r"astral-sh/setup-uv@[0-9a-f]{40}  # (\S+)", path.read_text()):
            assert re.fullmatch(r"v\d+\.\d+\.\d+", comment), path.name
