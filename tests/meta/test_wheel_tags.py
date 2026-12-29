r"""The wheels are built for the stable ABI: one per platform, five in all.

``test_dist_holds_the_five_abi3_wheels`` reads the names of the wheels in
``dist/`` and is skipped when there is none; ``build-wheels.yml`` runs it on the
merged artifact. Point ``WHEEL_DIR`` at another folder to check that one. The
other tests read the build configuration.
"""

from __future__ import annotations

import os
import re
import tomllib
from pathlib import Path

import pytest
import yaml

_ROOT = Path(__file__).resolve().parents[2]
_PLATFORMS = {
    "manylinux x86_64": r"manylinux[^-]*_x86_64[^-]*",
    "manylinux aarch64": r"manylinux[^-]*_aarch64[^-]*",
    "macosx arm64": r"macosx[^-]*_arm64",
    "macosx x86_64": r"macosx[^-]*_x86_64",
    "win_amd64": r"win_amd64",
}


def _problems(names: list[str]) -> list[str]:
    """Return what is wrong with a set of wheel file names; empty if nothing is."""
    found: list[str] = []
    platforms: list[str] = []
    for name in names:
        match name.removesuffix(".whl").split("-"):
            case [*_, "cp313", "abi3", platform]:
                hits = [
                    label
                    for label, pattern in _PLATFORMS.items()
                    if re.fullmatch(pattern, platform)
                ]
                if len(hits) == 1:
                    platforms += hits
                else:
                    found.append(f"{name}: platform {platform!r}")
            case _:
                found.append(f"{name}: not a cp313-abi3 wheel")
    if sorted(platforms) != sorted(_PLATFORMS):
        found.append(f"platforms {sorted(platforms)}, expected {sorted(_PLATFORMS)}")
    return found


def _wheel(platform: str, tags: str = "cp313-abi3") -> str:
    return f"spectrafit_core-0.1.3-{tags}-{platform}.whl"


_FIVE = [
    _wheel("manylinux_2_28_x86_64"),
    _wheel("manylinux_2_28_aarch64"),
    _wheel("macosx_11_0_arm64"),
    _wheel("macosx_10_12_x86_64"),
    _wheel("win_amd64"),
]


@pytest.mark.parametrize(
    ("names", "good"),
    [
        (_FIVE, True),
        (_FIVE[:-1], False),
        ([*_FIVE, _wheel("win_amd64")], False),
        ([*_FIVE, _wheel("win_amd64", "cp314-cp314")], False),
        ([_wheel("manylinux_2_28_x86_64", "cp313-cp313"), *_FIVE[1:]], False),
        ([*_FIVE[:2], _wheel("macosx_10_12_universal2"), *_FIVE[3:]], False),
    ],
    ids=["five", "four", "twice", "cp314", "no abi3", "universal2"],
)
def test_the_check_of_the_names(names: list[str], good: bool) -> None:
    assert (_problems(names) == []) is good


def test_dist_holds_the_five_abi3_wheels() -> None:
    directory = Path(os.environ.get("WHEEL_DIR", _ROOT / "dist"))
    names = sorted(path.name for path in directory.glob("*.whl"))
    if not names:
        pytest.skip(f"NOT CHECKED: no wheel in {directory}")
    assert _problems(names) == []


def test_the_extension_is_built_for_the_stable_abi() -> None:
    manifest = tomllib.loads(
        (_ROOT / "crates/spectrafit-core/Cargo.toml").read_text(encoding="utf-8"),
    )
    assert "abi3-py313" in manifest["dependencies"]["pyo3"]["features"]


def test_the_build_workflow_builds_the_five_platforms() -> None:
    workflow = yaml.safe_load(
        (_ROOT / ".github/workflows/build-wheels.yml").read_text(encoding="utf-8"),
    )
    job = workflow["jobs"]["build-wheels"]
    legs = {(leg["os"], leg["target"]) for leg in job["strategy"]["matrix"]["include"]}
    assert legs == {
        ("ubuntu-latest", "x86_64"),
        ("ubuntu-24.04-arm", "aarch64"),
        ("macos-latest", "aarch64-apple-darwin"),
        ("macos-latest", "x86_64-apple-darwin"),
        ("windows-latest", "x86_64"),
    }
    merge = "\n".join(step.get("run", "") for step in workflow["jobs"]["build"]["steps"])
    assert "tests/meta/test_wheel_tags.py" in merge


def test_no_version_specific_binary_shadows_the_abi3_one() -> None:
    """A ``_core.cpython-*`` file is imported before ``_core.abi3.so``.

    ``maturin develop`` does not remove the binary of an earlier build for one
    CPython version, which would then stay in use.
    """
    source = _ROOT / "python/spectrafit_core"
    stale = sorted(path.name for path in source.glob("_core.cp*"))
    assert not stale, f"remove {stale} from {source}"
