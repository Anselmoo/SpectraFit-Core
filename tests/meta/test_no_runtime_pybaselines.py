"""pybaselines is a dependency of the tests and never of the package.

The declared dependencies, the lock file and the metadata of the installed build are read here. The
jobs that build wheels run ``scripts/check_wheel_requirements.py`` over the finished files, and its
own behaviour is tested here on small wheels.
"""

from __future__ import annotations

import ast
import subprocess
import sys
import tomllib
import zipfile
from importlib.metadata import requires
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check_wheel_requirements.py"
RUNTIME = ["numpy>=2.4.4", "pydantic>=2.13.3"]


def _project() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_only_the_group_of_the_tests_names_it() -> None:
    config = _project()
    project = config["project"]
    assert "pybaselines" not in str(project["dependencies"])
    assert "pybaselines" not in str(project["optional-dependencies"])
    assert "pybaselines" not in str(config["build-system"])
    groups = config["dependency-groups"]
    assert [name for name, wants in groups.items() if "pybaselines" in str(wants)] == [
        "test-oracles",
    ]
    assert groups["test-oracles"] == ["pybaselines==1.2.1"]
    assert {"include-group": "test-oracles"} in groups["dev"]


def test_the_lock_file_agrees() -> None:
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    (package,) = [p for p in lock["package"] if p["name"] == "spectrafit-core"]
    assert "pybaselines" not in str(package["dependencies"])
    assert "pybaselines" not in str(package["optional-dependencies"])
    assert "pybaselines" not in str(package["metadata"]["requires-dist"])
    (locked,) = [p for p in lock["package"] if p["name"] == "pybaselines"]
    assert locked["version"] == "1.2.1"


def test_no_module_of_the_package_imports_it() -> None:
    modules = sorted((ROOT / "python" / "spectrafit_core").rglob("*.py"))
    assert modules
    for module in modules:
        for node in ast.walk(ast.parse(module.read_text(encoding="utf-8"))):
            match node:
                case ast.Import(names=names):
                    imported = [alias.name for alias in names]
                case ast.ImportFrom(module=str(name)):
                    imported = [name]
                case _:
                    continue
            assert "pybaselines" not in {name.split(".")[0] for name in imported}, module


def test_the_installed_build_does_not_ask_for_it() -> None:
    """The metadata that the build tool wrote for the wheel these tests run on."""
    wanted = requires("spectrafit-core")
    assert wanted
    assert not [line for line in wanted if "pybaselines" in line.lower()]


def _wheel(folder: Path, requirements: list[str]) -> Path:
    path = folder / "spectrafit_core-0.0.0-py3-none-any.whl"
    lines = ["Metadata-Version: 2.4", "Name: spectrafit-core", "Version: 0.0.0"]
    lines += [f"Requires-Dist: {requirement}" for requirement in requirements]
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("spectrafit_core-0.0.0.dist-info/METADATA", "\n".join(lines) + "\n\nText")
    return path


def _check(path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(path)],
        capture_output=True,
        text=True,
        check=False,
    )


def test_the_check_of_a_wheel_accepts_what_the_package_needs(tmp_path: Path) -> None:
    _wheel(tmp_path, [*RUNTIME, 'lmfit>=1.3.4 ; extra == "benchmark"'])
    done = _check(tmp_path)
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize(
    ("requirements", "message"),
    [
        ([*RUNTIME, "pybaselines==1.2.1"], "tests only"),
        ([*RUNTIME, 'PyBaselines ; extra == "baselines"'], "tests only"),
        ([*RUNTIME, "scipy>=1.6"], "no run-time dependency"),
        (RUNTIME[:1], "pydantic is not asked for"),
    ],
)
def test_the_check_of_a_wheel_refuses_anything_else(
    requirements: list[str],
    message: str,
    tmp_path: Path,
) -> None:
    done = _check(_wheel(tmp_path, requirements))
    assert done.returncode == 1
    assert message in done.stderr


def test_the_check_of_a_wheel_needs_a_wheel(tmp_path: Path) -> None:
    assert _check(tmp_path).returncode == 1
    (tmp_path / "broken.whl").write_text("no archive", encoding="utf-8")
    assert _check(tmp_path).returncode == 1


def test_the_jobs_that_build_wheels_run_the_check() -> None:
    call = "scripts/check_wheel_requirements.py"
    for name in (".github/workflows/build-wheels.yml", "scripts/rc_wheel_publish.sh"):
        path = ROOT / name
        if path.is_file():
            assert call in path.read_text(encoding="utf-8"), name
