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
    for arg in (
        "LLVM_COV_SHA256",
        "LYCHEE_SHA256",
        "SHELLCHECK_SHA256",
        "NEXTEST_SHA256",
        "MUTANTS_SHA256",
        "CARGO_DENY",
    ):
        assert arg in script
    for event in ("pull_request", "push"):
        assert set(workflow[True][event]["paths"]) >= {
            ".gitlab/20-lint.yml",
            "scripts/install_cargo_mutants.sh",
            "scripts/install_cargo_nextest.sh",
        }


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


def _detected() -> dict[str, list[tuple[str, str]]]:
    """What the custom managers find: the name, then each file with the version in it."""
    tracked = [
        path
        for folder in (".github/workflows", ".gitlab", "scripts", "tests/meta")
        for path in (_ROOT / folder).rglob("*")
        if path.is_file() and path.suffix in {".py", ".sh", ".toml", ".yml"}
    ]
    found: dict[str, list[tuple[str, str]]] = {}
    for manager in json.loads(_CONFIG.read_text())["customManagers"]:
        for path in [*tracked, _ROOT / ".pre-commit-config.yaml"]:
            name = path.relative_to(_ROOT).as_posix()
            if not any(re.search(p.strip("/"), name) for p in manager["managerFilePatterns"]):
                continue
            text = path.read_text(encoding="utf-8")
            for pattern in manager["matchStrings"]:
                matches = list(re.finditer(pattern.replace("(?<", "(?P<"), text))
                for match in matches:
                    dep = manager.get("depNameTemplate") or match["depName"]
                    found.setdefault(dep, []).append((name, match["currentValue"]))
    return found


@pytest.mark.parametrize(
    ("name", "files"),
    [
        (
            "koalaman/shellcheck",
            [
                ".github/workflows/pre-commit-check.yml",
                ".gitlab/20-lint.yml",
                ".pre-commit-config.yaml",
            ],
        ),
        ("rust-lang/rust", [".github/workflows/build-wheels.yml", "scripts/dev_wheel_build.sh"]),
        ("ghcr.io/pyo3/maturin", ["scripts/dev_wheel_build.sh"]),
        ("nextest-rs/nextest", ["scripts/install_cargo_nextest.sh"]),
        ("cargo-mutants", ["scripts/install_cargo_mutants.sh"]),
        ("EmbarkStudios/cargo-deny", [".gitlab/20-lint.yml"] * 2),
        ("mypy", [".gitlab/20-lint.yml"]),
        (
            "twine",
            [".github/workflows/build-wheels.yml", "tests/meta/test_upload_workflow_shape.py"],
        ),
        (
            "packaging",
            [".github/workflows/build-wheels.yml", "tests/meta/test_upload_workflow_shape.py"],
        ),
        ("mermaid", ["scripts/vendored_assets.toml"]),
    ],
)
def test_a_pin_outside_the_manifests_is_found_at_each_place(name: str, files: list[str]) -> None:
    """A pattern that no longer fits its file finds nothing, and Renovate does not say so."""
    found = _detected()[name]
    assert sorted(file for file, _ in found) == sorted(files)
    assert len({version for _, version in found}) == 1


def test_every_vendored_file_with_an_address_is_watched() -> None:
    listed = tomllib.loads((_ROOT / "scripts" / "vendored_assets.toml").read_text())["asset"]
    found = [
        version
        for places in _detected().values()
        for file, version in places
        if file == "scripts/vendored_assets.toml"
    ]
    assert sorted(found) == sorted(asset["version"] for asset in listed if "url" in asset)


def test_the_rust_that_a_person_signs_off_is_not_moved_by_the_bot() -> None:
    for manager in json.loads(_CONFIG.read_text())["customManagers"]:
        for pattern in manager["managerFilePatterns"]:
            assert not re.search(pattern.strip("/"), "scripts/third_party_notices.toml")
