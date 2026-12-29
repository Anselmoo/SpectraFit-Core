"""Guard: no LAPACK or BLAS backend may re-enter the Rust build.

The core keeps its linear algebra in pure Rust (faer, nalgebra). The VarPro
path calls ``LevMarSolver::solve`` of the ``varpro`` crate, which runs the
pure-nalgebra SVD solver; the crate's ``lapack-*`` features only add the QR
solvers the core never calls, at the price of a Fortran build (netlib) on
Linux and a second, platform-dependent numerical stack. These tests fail if a
LAPACK/BLAS crate reappears in ``Cargo.lock`` or a manifest asks for a
``lapack-*`` / ``blas-*`` feature again. A script checks the same in CI: the
dependency tree for Linux and macOS, and a build without gfortran and CMake.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]

FORBIDDEN_CRATES: frozenset[str] = frozenset(
    {
        "accelerate-src",
        "blas",
        "blas-src",
        "blas-sys",
        "intel-mkl-src",
        "lapack",
        "lapack-src",
        "lapack-sys",
        "lapacke",
        "nalgebra-lapack",
        "ndarray-linalg",
        "netlib-src",
        "openblas-build",
        "openblas-src",
    },
)

_FEATURE = re.compile(r"""["'](?:lapack|blas)-[a-z0-9-]+["']""")


def _manifests() -> list[Path]:
    return [_ROOT / "Cargo.toml", *sorted((_ROOT / "crates").glob("*/Cargo.toml"))]


def test_cargo_lock_has_no_lapack_or_blas_crate() -> None:
    lock = tomllib.loads((_ROOT / "Cargo.lock").read_text(encoding="utf-8"))
    names = {str(pkg["name"]) for pkg in lock["package"]}
    assert names.isdisjoint(FORBIDDEN_CRATES), sorted(names & FORBIDDEN_CRATES)


def test_no_manifest_requests_a_lapack_or_blas_feature() -> None:
    offenders: list[str] = []
    for manifest in _manifests():
        for number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("#", 1)[0]
            if _FEATURE.search(code):
                offenders.append(f"{manifest.relative_to(_ROOT)}:{number}: {line.strip()}")
    assert not offenders, "\n".join(offenders)


def test_the_guard_scans_every_workspace_manifest() -> None:
    manifests = _manifests()
    assert (_ROOT / "crates" / "spectrafit-varpro" / "Cargo.toml") in manifests
    assert len(manifests) >= 10, manifests


_TREE_CHECK = "scripts/check_native_dependencies.sh"
_BUILD = "scripts/build_without_fortran.sh"


def _job(file: str, name: str) -> str:
    """The text of one job of a GitLab CI file."""
    text = (_ROOT / file).read_text(encoding="utf-8")
    assert f"\n{name}:\n" in text, name
    return re.split(r"\n(?=[\w.:-]+:\n)", text.split(f"\n{name}:\n", 1)[1])[0]


def test_ci_builds_on_an_image_without_fortran() -> None:
    job = _job(".gitlab/50-build.yml", "build:no-fortran")
    # A stock image of the Rust project: neither tool is in it, whatever the CI image holds.
    assert re.search(r"^  image: rust:\d+\.\d+\.\d+-bookworm$", job, re.MULTILINE), job
    assert f"bash {_BUILD}\n" in job
    assert "allow_failure" not in job


def test_ci_runs_the_tree_check() -> None:
    assert f"bash {_TREE_CHECK}\n" in _job(".gitlab/30-test.yml", "test:rust")
    workflow = (_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert f"bash {_TREE_CHECK}\n" in workflow


def _tool(folder: Path, name: str, output: str = "") -> None:
    """A stand-in for a command: it writes its arguments to ``calls`` and prints ``output``."""
    path = folder / name
    path.write_text(
        f"#!/bin/bash\necho \"{name} $*\" >> '{folder}/calls'\nprintf '%s\\n' '{output}'\n",
        encoding="utf-8",
    )
    path.chmod(0o755)


def _run(script: str, folder: Path) -> subprocess.CompletedProcess[str]:
    """Run ``script`` where only ``grep`` and the commands in ``folder`` exist."""
    grep, bash = shutil.which("grep"), shutil.which("bash")
    assert grep is not None
    assert bash is not None
    (folder / "grep").symlink_to(grep)
    return subprocess.run(
        [bash, str(_ROOT / script)],
        env={"PATH": str(folder)},
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    ("tree", "code"),
    [
        ("faer v0.24.0", 0),
        ("faer v0.24.0\nlapack-src v0.11.0", 1),
        ("faer v0.24.0\naccelerate-src v0.3.2", 1),
        ("faer v0.24.0\nopenblas-src v0.10.0", 1),
        ("faer v0.24.0\nnetlib-src v0.8.0", 1),
        ("", 1),
    ],
)
def test_the_tree_check_refuses_a_backend_and_an_empty_tree(
    tmp_path: Path,
    tree: str,
    code: int,
) -> None:
    _tool(tmp_path, "cargo", tree)
    done = _run(_TREE_CHECK, tmp_path)
    assert done.returncode == code, done.stdout + done.stderr
    calls = (tmp_path / "calls").read_text(encoding="utf-8")
    assert "--target x86_64-unknown-linux-gnu" in calls
    assert ("--target aarch64-apple-darwin" in calls) is (code == 0)


@pytest.mark.parametrize("present", [None, "gfortran", "cmake"])
def test_the_build_needs_both_tools_to_be_absent(tmp_path: Path, present: str | None) -> None:
    _tool(tmp_path, "cargo")
    if present:
        _tool(tmp_path, present)
    done = _run(_BUILD, tmp_path)
    assert (done.returncode == 0) is (present is None), done.stdout + done.stderr
    built = (tmp_path / "calls").exists()
    assert built is (present is None)


def test_no_crate_manifest_names_a_backend_not_even_in_a_comment() -> None:
    offenders = [
        f"{manifest.relative_to(_ROOT)}:{number}: {line.strip()}"
        for manifest in _manifests()[1:]
        for number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1)
        if re.search(r"lapack|blas|accelerate", line, re.IGNORECASE)
    ]
    assert not offenders, "\n".join(offenders)
