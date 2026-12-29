"""Pin the release maturity metadata so an accidental revert to alpha is caught.

The next series starts with alphas on purpose: ``0.2.0-alpha.1`` is a release like any other. So an
alpha is allowed now, but only of the series that ``[tool.spectrafit] next_version`` names, and only
while that series has no final release. Every other alpha is still the accident this file is about.

Design note (changed at the 0.1.0 release). This guard used to assert the exact
literal ``version == "0.1.0b1"``, deliberately, so that every beta bump required
a conscious edit here. That trade-off stopped paying at 0.1.0, for two reasons:

1. ``rrt`` now owns the version across ten targets (see
   ``[[tool.rrt.version_targets]]`` in ``pyproject.toml``). It does not rewrite
   tests, so an exact pin would leave a red suite after every single
   ``rrt bump`` — turning the guard into routine noise, which is how guards get
   deleted rather than heeded.
2. The literal pin never actually expressed the invariant. What matters is not
   "the version is exactly this string" but "the project has not silently
   regressed to alpha maturity". That is now asserted directly, and holds across
   bumps without edits.

So the exact-version assertion is gone and the anti-alpha invariant is asserted
on its own terms, in both places maturity is declared: the version string and
the trove classifiers.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

_PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"

# Every alpha spelling: 0.1.0a1, 0.1.0alpha1, 0.1.0-a1, 0.1.0.a1, 0.1.0-alpha.1 …
# The lookbehind keeps the last letter of "beta" out.
_ALPHA_MARKER = re.compile(r"(?<![a-z])[-_.]?(?:a|alpha)[-_.]?\d*$", re.IGNORECASE)


def _project() -> dict:
    return tomllib.loads(_PYPROJECT.read_text())["project"]


def _is_accidental_alpha(version: str, next_version: str, changelog: str) -> bool:
    """Whether ``version`` is an alpha that nobody announced, or one of a finished series."""
    marker = _ALPHA_MARKER.search(version)
    if marker is None:
        return False
    series = version[: marker.start()]
    return series != next_version or f"\n## [{series}]" in changelog


def test_an_alpha_belongs_to_the_announced_series() -> None:
    version = _project()["version"]
    next_version = tomllib.loads(_PYPROJECT.read_text())["tool"]["spectrafit"]["next_version"]
    changelog = _PYPROJECT.with_name("CHANGELOG.md").read_text(encoding="utf-8")
    assert not _is_accidental_alpha(version, next_version, changelog), (
        f"version {version!r} is an alpha, but next_version is {next_version!r} or that version "
        "is released already; this project declares beta-or-later maturity"
    )


@pytest.mark.parametrize(
    ("version", "accidental"),
    [
        ("0.1.3", False),
        ("0.2.0", False),
        ("0.2.0-beta", False),
        ("0.2.0-beta.1", False),
        ("0.2.0-rc.1", False),
        ("0.2.0-alpha.1", False),
        ("0.2.0a1", False),
        ("0.1.3-alpha.1", True),
        ("0.1.3a1", True),
        ("0.1.4-alpha.1", True),
        ("0.1.4a1", True),
        ("0.3.0-alpha.1", True),
        ("0.3.0.a1", True),
    ],
)
def test_which_alpha_is_an_accident(version: str, accidental: bool) -> None:
    changelog = "\n## [Unreleased]\n\n## [0.2.0-alpha.1] - x\n\n## [0.1.3] - x\n"
    assert _is_accidental_alpha(version, "0.2.0", changelog) is accidental
    assert _is_accidental_alpha("0.2.0-alpha.2", "0.2.0", changelog + "\n## [0.2.0] - x\n")


def test_version_is_semver_parseable() -> None:
    """``rrt bump`` parses the canonical version with a strict semver 2.0 regex.

    A PEP 440 pre-release spelling such as ``0.1.0b1`` is *not* valid semver, and
    while ``pyproject.toml`` carried one, every ``rrt bump`` — including
    ``--dry-run`` — aborted with ``Invalid semver``, so the repo could not cut a
    release at all. Dropping to plain ``0.1.0`` resolved it.
    This test stops it silently regressing: a future pre-release must be spelled
    semver-style (``0.1.1-beta.1``), not PEP 440 style (``0.1.1b1``).
    """
    version = _project()["version"]
    semver = re.compile(
        r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
        r"(?:-[0-9A-Za-z]+(?:\.[0-9A-Za-z]+)*)?"
        r"(?:\+[0-9A-Za-z]+(?:\.[0-9A-Za-z]+)*)?$",
    )
    assert semver.match(version), (
        f"version {version!r} is not semver-parseable, so `rrt bump` cannot read "
        "it; spell pre-releases semver-style (0.1.1-beta.1), not PEP 440 style"
    )


def test_classifier_is_beta() -> None:
    classifiers = _project()["classifiers"]
    assert "Development Status :: 4 - Beta" in classifiers
    assert "Development Status :: 3 - Alpha" not in classifiers
