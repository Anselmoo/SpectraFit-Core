"""The dependency policy of the Rust crates and the CI jobs that hold it.

The rules are written out in ``docs/contributor-guide/dependency-policy.md``.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]


def _toml(name: str) -> dict:
    return tomllib.loads((_ROOT / name).read_text(encoding="utf-8"))


def _job(name: str) -> str:
    text = (_ROOT / ".gitlab/20-lint.yml").read_text(encoding="utf-8")
    body = text.split(f"\n{name}:\n", 1)[1]
    return re.split(r"\n(?=[a-z][\w:.-]*:\n)", body)[0]


def _requirements() -> dict[str, str]:
    """Return the version requirement of every outside dependency of the workspace."""
    table = _toml("Cargo.toml")["workspace"]["dependencies"]
    return {
        name: spec if isinstance(spec, str) else spec["version"]
        for name, spec in table.items()
        if isinstance(spec, str) or "version" in spec
    }


def test_every_requirement_names_a_full_lowest_version() -> None:
    """``x.y`` or ``x`` would claim that the oldest release of the line builds."""
    loose = {
        name: req
        for name, req in _requirements().items()
        if not re.fullmatch(r"\d+\.\d+\.\d+", req)
    }
    assert not loose


def test_ci_builds_with_the_lowest_direct_versions() -> None:
    job = _job("lint:rust-lowest")
    assert "cargo +nightly update -Z direct-minimal-versions\n" in job
    assert "cargo build --workspace --exclude spectrafit-ode --locked\n" in job
    assert "cargo build -p spectrafit-ode --locked\n" in job
    assert "allow_failure" not in job


def test_ci_checks_the_declared_minimum_rust() -> None:
    declared = _toml("Cargo.toml")["workspace"]["package"]["rust-version"]
    job = _job("lint:rust-msrv")
    assert f"cargo +{declared} check --workspace --locked\n" in job
    assert "allow_failure" not in job


# Outside crates whose newest release still requires thiserror 1.
_UPSTREAM_ON_THISERROR_1 = {"varpro", "sysctl"}


def _members() -> set[str]:
    return {path.parent.name for path in (_ROOT / "crates").glob("*/Cargo.toml")}


def _on_thiserror_1() -> set[str]:
    """Return the packages of Cargo.lock that depend on thiserror 1."""
    packages = _toml("Cargo.lock")["package"]
    versions = {p["version"] for p in packages if p["name"] == "thiserror"}
    old = {f"thiserror {version}" for version in versions if version.startswith("1.")}
    if versions == {v for v in versions if v.startswith("1.")}:
        old.add("thiserror")
    return {p["name"] for p in packages if old & set(p.get("dependencies", []))}


def test_every_crate_takes_thiserror_from_the_workspace() -> None:
    for name in _members():
        manifest = _toml(f"crates/{name}/Cargo.toml")
        for table in ("dependencies", "dev-dependencies", "build-dependencies"):
            spec = manifest.get(table, {}).get("thiserror")
            assert spec in (None, {"workspace": True}), f"{name}: {spec}"


def test_only_named_crates_bring_thiserror_1() -> None:
    """While the workspace itself asks for version 1, its crates are expected."""
    expected = set(_UPSTREAM_ON_THISERROR_1)
    if _requirements()["thiserror"].startswith("1."):
        expected |= _members()
    assert _on_thiserror_1() <= expected


def test_deny_toml_names_every_crate_that_may_bring_thiserror_1() -> None:
    bans = _toml("deny.toml")["bans"]["deny"]
    (ban,) = [ban for ban in bans if ban["crate"] == "thiserror:<2"]
    wrappers = set(ban["wrappers"])
    assert _UPSTREAM_ON_THISERROR_1 <= wrappers <= _UPSTREAM_ON_THISERROR_1 | _members()
    assert _on_thiserror_1() <= wrappers


def test_ci_runs_cargo_deny_from_a_checked_download() -> None:
    job = _job("lint:rust-deny")
    assert re.search(r"echo \"[0-9a-f]{64}  \S+\" \| sha256sum -c -", job), job
    assert 'cargo-deny" check\n' in job
    assert _toml("deny.toml")["graph"]["all-features"] is True
    assert "allow_failure" not in job


def test_the_policy_page_states_the_declared_minimum_and_is_in_the_navigation() -> None:
    page = (_ROOT / "docs/contributor-guide/dependency-policy.md").read_text(encoding="utf-8")
    assert _toml("Cargo.toml")["workspace"]["package"]["rust-version"] in page
    for job in ("lint:rust-msrv", "lint:rust-deny", "lint:rust-lowest"):
        assert f"`{job}`" in page
    nav = (_ROOT / "zensical.toml").read_text(encoding="utf-8")
    assert '"contributor-guide/dependency-policy.md"' in nav
