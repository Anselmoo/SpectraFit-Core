"""The test-only cargo feature ``panic-probe`` never reaches a wheel.

``panic-probe`` (``crates/spectrafit-core/Cargo.toml``) makes every guarded
``_core`` entry point panic while ``SPECTRAFIT_CORE_PANIC_PROBE`` is set, so the
panic-boundary tests have a real Rust panic to catch. A wheel built with it
would hand that switch to every user. Each wheel build (release, rc, dev, and
the external dev-wheel repository, which runs plain ``maturin build --release``
on this tree) takes its features from the crate's ``default`` set and
``[tool.maturin] features`` unless its command line adds one.

The checks fail closed: the feature must be off by default, absent from
``[tool.maturin]``, enabled by no other crate, and named by exactly the
extension builds that feed the Python test jobs listed in
``_TEST_BUILD_SITES``. A new mention anywhere in the CI files, workflows or
scripts fails until it is added there on purpose.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FEATURE = "panic-probe"

#: (file, CI job or tox env) pairs whose extension build may enable the
#: feature: each one builds the ``.so`` for a pytest run and nothing else.
_TEST_BUILD_SITES = frozenset(
    {
        (".gitlab/50-build.yml", "build:ext:dev"),
        (".gitlab/30-test.yml", "test:python:rust-cov"),
        (".gitlab/tox.toml", "env.test-python-rust-cov"),
        (".github/workflows/ci.yml", "build-and-test"),
        (".github/workflows/ci.yml", "test-matrix"),
    },
)

#: (file, CI job or tox env) pairs whose pytest run must fail, not skip, when
#: the extension lacks the feature (``SPECTRAFIT_CORE_REQUIRE_PANIC_PROBE``).
_REQUIRING_TEST_RUNS = frozenset(
    {
        (".gitlab/30-test.yml", "test:python:pytest"),
        (".gitlab/30-test.yml", "test:python:rust-cov"),
        (".gitlab/tox.toml", "env.test-python-rust-cov"),
        (".github/workflows/ci.yml", "build-and-test"),
        (".github/workflows/ci.yml", "test-matrix"),
    },
)

#: Files that carry CI jobs, workflows, build scripts or wheel configuration.
_SCANNED_GLOBS = (
    ".gitlab-ci.yml",
    ".gitlab/**/*",
    ".github/workflows/*",
    "scripts/**/*",
    "pyproject.toml",
    "justfile",
    "Makefile",
)

_GITLAB_JOB_RE = re.compile(r"^([A-Za-z0-9_.:\-]+):\s*$")
_GITHUB_JOB_RE = re.compile(r"^  ([A-Za-z0-9_\-]+):\s*$")
_TOML_TABLE_RE = re.compile(r"^\[([^\]]+)\]\s*$")


def _enclosing_section(path: Path, lineno: int) -> str:
    """Name the CI job, workflow job or TOML table that contains line ``lineno``."""
    lines = path.read_text(encoding="utf-8").splitlines()[:lineno]
    if path.suffix == ".toml":
        pattern = _TOML_TABLE_RE
    elif ".github" in path.parts:
        pattern = _GITHUB_JOB_RE
    else:
        pattern = _GITLAB_JOB_RE
    for line in reversed(lines):
        match = pattern.match(line)
        if match:
            return match.group(1)
    return "<top level>"


def _mentions(token: str) -> set[tuple[str, str]]:
    """Every (file, section) in the scanned build files that names ``token``."""
    found: set[tuple[str, str]] = set()
    for glob in _SCANNED_GLOBS:
        for path in ROOT.glob(glob):
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            for lineno, line in enumerate(text.splitlines(), start=1):
                if token in line:
                    rel = path.relative_to(ROOT).as_posix()
                    found.add((rel, _enclosing_section(path, lineno)))
    return found


def test_feature_is_named_only_by_the_python_test_builds() -> None:
    assert _mentions(FEATURE) == _TEST_BUILD_SITES


def test_every_python_test_run_of_a_probe_build_requires_the_probe() -> None:
    assert _mentions("SPECTRAFIT_CORE_REQUIRE_PANIC_PROBE") == _REQUIRING_TEST_RUNS


def test_feature_is_not_a_default_feature() -> None:
    manifest = tomllib.loads(
        (ROOT / "crates/spectrafit-core/Cargo.toml").read_text(encoding="utf-8"),
    )
    features = manifest["features"]
    assert features[FEATURE] == []
    assert FEATURE not in features.get("default", [])


def test_maturin_config_does_not_enable_the_feature() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    maturin_features = pyproject["tool"]["maturin"].get("features", [])
    assert not any(FEATURE in feature for feature in maturin_features)


def test_no_other_manifest_enables_the_feature() -> None:
    manifests = [ROOT / "Cargo.toml", *sorted(ROOT.glob("crates/*/Cargo.toml"))]
    offenders = [
        path.relative_to(ROOT).as_posix()
        for path in manifests
        if path != ROOT / "crates/spectrafit-core/Cargo.toml"
        and FEATURE in path.read_text(encoding="utf-8")
    ]
    assert offenders == []
