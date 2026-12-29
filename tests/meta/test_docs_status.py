"""The version on the home page and in the banner comes from the package."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("render_status", ROOT / "docs" / "_render_status.py")
assert spec
assert spec.loader
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.parametrize("version", ["0.2.0a1", "0.2.0-alpha.1"])
def test_a_pre_release_names_the_stable_version_too(version: str) -> None:
    """A reader must see which version a plain install gives, in the spelling of ``pip``."""
    badge, banner = module.render(version, "0.1.3")
    assert "Status: alpha (0.2.0a1)" in badge
    assert "Stable: 0.1.3" in badge
    assert "0.2.0a1, an alpha for testing" in banner
    assert "The stable version is 0.1.3" in banner
    assert "pip install spectrafit-core==0.2.0a1" in banner


@pytest.mark.parametrize(("version", "status"), [("0.2.0", "beta"), ("1.0.0", "stable")])
def test_a_final_version_stands_alone(version: str, status: str) -> None:
    """Without a pre-release there is only one version to name."""
    badge, banner = module.render(version, version)
    assert f"Status: {status} ({version})" in badge
    assert "Stable:" not in badge
    assert "pip install" not in banner


@pytest.mark.parametrize("alpha", ["0.2.0a1", "0.2.0-alpha.1"])
def test_the_stable_version_skips_pre_releases(alpha: str) -> None:
    """A section of an alpha above the last stable one does not count."""
    text = f"## [Unreleased]\n## [{alpha}] - 2026-12-28\n## [0.1.3] - 2026-11-16\n## [0.1.2]\n"
    assert module.stable_version(text) == "0.1.3"


@pytest.mark.parametrize("template", ["home.html", "main.html"])
def test_no_template_has_a_version_of_its_own(template: str) -> None:
    """A number typed into a template goes stale at the next release."""
    text = (ROOT / "overrides" / template).read_text(encoding="utf-8")
    assert "_generated/status-" in text
    assert "0.1.3" not in text
