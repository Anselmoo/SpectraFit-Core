"""What ``Cargo.lock`` and the crate manifests must and must not contain.

The bindings are built on PyO3 and rust-numpy 0.30. The linear algebra is pure
Rust (faer, nalgebra): no BLAS or LAPACK crate is locked and no manifest asks a
dependency for such a feature. ``tests/meta/test_no_lapack.py`` checks a shorter
list of names; the list here is the full one.

Two things a plain ``cargo update`` could undo are held here as well: versions
that the oldest supported Rust can build, and pest without the crates that grow
the stack.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
MANIFESTS = [ROOT / "Cargo.toml", *sorted((ROOT / "crates").glob("*/Cargo.toml"))]
VARPRO = ROOT / "crates" / "spectrafit-varpro" / "Cargo.toml"

DENIED = frozenset(
    {
        "accelerate-src",
        "blas",
        "blas-src",
        "blas-sys",
        "cblas-sys",
        "intel-mkl-src",
        "lapack",
        "lapack-src",
        "lapack-sys",
        "mkl-src",
        "nalgebra-lapack",
        "netlib-src",
        "openblas-src",
    },
)
_DENIED_FEATURE = re.compile(r"lapack|blas|accelerate|netlib")


def _packages() -> dict[str, list[str]]:
    """Locked package names, each with its locked versions."""
    lock = tomllib.loads((ROOT / "Cargo.lock").read_text(encoding="utf-8"))
    packages: dict[str, list[str]] = {}
    for package in lock["package"]:
        packages.setdefault(str(package["name"]), []).append(str(package["version"]))
    return packages


def _dependency_tables(table: dict[str, Any]) -> list[dict[str, Any]]:
    """Every ``*dependencies`` table of a manifest, target and workspace ones included."""
    found: list[dict[str, Any]] = []
    for key, value in table.items():
        match value:
            case dict() if key.endswith("dependencies"):
                found.append(value)
            case dict():
                found.extend(_dependency_tables(value))
    return found


def _requested_features(manifest: Path) -> list[str]:
    """``name/feature`` for every dependency feature a manifest requests."""
    data = tomllib.loads(manifest.read_text(encoding="utf-8"))
    requested = [
        f"{name}/{feature}"
        for table in _dependency_tables(data)
        for name, spec in table.items()
        if isinstance(spec, dict)
        for feature in spec.get("features", [])
    ]
    forwarded = [item for items in data.get("features", {}).values() for item in items]
    return requested + forwarded


@pytest.mark.parametrize("name", ["pyo3", "numpy"])
def test_binding_crates_are_locked_at_0_30(name: str) -> None:
    versions = _packages()[name]
    assert versions, name
    assert all(version.startswith("0.30.") for version in versions), versions


def test_the_lock_holds_no_blas_or_lapack_crate() -> None:
    names = set(_packages())
    assert names & DENIED == set()


def test_the_lock_holds_the_rust_linear_algebra() -> None:
    """Positive control: an empty or misread lock would pass the test above."""
    assert {"faer", "nalgebra"} <= set(_packages())


def test_no_manifest_requests_a_blas_or_lapack_feature() -> None:
    assert VARPRO in MANIFESTS
    offenders = [
        f"{manifest.relative_to(ROOT)}: {feature}"
        for manifest in MANIFESTS
        for feature in _requested_features(manifest)
        if _DENIED_FEATURE.search(feature.split("/", 1)[-1])
    ]
    assert offenders == []


def test_varpro_is_one_workspace_dependency_on_every_target() -> None:
    """Comments of the manifest may name the backends; its tables may not."""
    data = tomllib.loads(VARPRO.read_text(encoding="utf-8"))
    assert not re.search(r"lapack|blas|accelerate", str(data))
    specs = [t["varpro"] for t in _dependency_tables(data) if "varpro" in t]
    assert specs == [{"workspace": True}]
    assert "target" not in data


def test_updates_of_the_lock_respect_the_oldest_supported_rust() -> None:
    """Resolver 3 prefers versions that the declared ``rust-version`` can build."""
    workspace = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))["workspace"]
    assert workspace["resolver"] == "3"
    assert workspace["package"]["rust-version"]


def test_the_parser_of_faer_brings_no_native_code() -> None:
    """``pest`` after 2.9.2 needs ``stacker`` and ``psm``, which assembles a file.

    To repair the lock after an update: ``cargo update -p <crate> --precise 2.9.2``
    for pest, pest_derive, pest_generator and pest_meta.
    """
    packages = _packages()
    assert "pest" in packages
    assert {"pest_stack_guard", "psm", "stacker"} & set(packages) == set()
