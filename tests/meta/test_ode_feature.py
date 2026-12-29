"""The ODE crate stays out of the wheel and out of the jobs that do not test it.

``spectrafit-ode`` brings a dozen crates that nothing else uses. ``spectrafit-core`` and
``spectrafit-models``, whose ``kinetic_ode`` it solves, therefore link it only with the feature
``ode``, no wheel build switches that on, and
every command that builds the whole workspace leaves the crate out. One CI job per
system builds and tests it through ``scripts/check_ode_crate.sh``. That script also reads
the resolved dependency tree; the tests here read the manifests and the CI files.
"""

from __future__ import annotations

import ast
import re
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
CRATE = "spectrafit-ode"
CHECK = "bash scripts/check_ode_crate.sh"
CHECK_PYTHON = "bash scripts/check_ode_python.sh"
MANIFESTS = {path.parent.name: path for path in sorted(ROOT.glob("crates/*/Cargo.toml"))}

#: Files with commands that build crates.
_BUILD_FILES = (
    *sorted(ROOT.glob(".gitlab/*.yml")),
    *sorted(ROOT.glob(".github/workflows/*.yml")),
    ROOT / ".gitlab/tox.toml",
    ROOT / ".pre-commit-config.yaml",
    ROOT / "pyproject.toml",
)
_WORKSPACE_BUILD = re.compile(
    r"^(?!\s*#).*\bcargo (?:build|check|clippy|test|nextest run) --workspace.*$",
    re.MULTILINE,
)


def _manifest(name: str) -> dict[str, Any]:
    return tomllib.loads(MANIFESTS[name].read_text(encoding="utf-8"))


def _always_linked(name: str) -> set[str]:
    """Workspace crates that ``name`` brings without any feature."""
    found: set[str] = set()
    todo = [name]
    while todo:
        for dependency, spec in _manifest(todo.pop())["dependencies"].items():
            optional = isinstance(spec, dict) and spec.get("optional", False)
            if dependency in MANIFESTS and not optional and dependency not in found:
                found.add(dependency)
                todo.append(dependency)
    return found


def test_the_bindings_link_the_crate_only_with_the_feature() -> None:
    core = _manifest("spectrafit-core")
    assert core["dependencies"][CRATE] == {"workspace": True, "optional": True}
    assert core["features"]["ode"] == [f"dep:{CRATE}", "spectrafit-models/ode"]
    assert core["features"].get("default", []) == []
    models = _manifest("spectrafit-models")
    assert models["dependencies"][CRATE] == {"workspace": True, "optional": True}
    assert models["features"]["ode"] == [f"dep:{CRATE}"]
    assert models["features"].get("default", []) == []
    linked = _always_linked("spectrafit-core")
    assert "spectrafit-types" in linked
    assert CRATE not in linked


def test_only_the_ode_crate_depends_on_the_solver_library() -> None:
    users = [name for name in MANIFESTS if "diffsol" in _manifest(name).get("dependencies", {})]
    assert users == [CRATE]


def test_no_wheel_build_switches_the_feature_on() -> None:
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert config["tool"]["maturin"]["features"] == ["pyo3/extension-module"]
    named = re.compile(r"(?:--features|-F)[ =]\S*\bode\b|--all-features")
    for path in _BUILD_FILES:
        text = path.read_text(encoding="utf-8")
        lines = [line for line in text.splitlines() if not line.lstrip().startswith("#")]
        assert [line for line in lines if named.search(line)] == [], path.name


def test_the_sdist_holds_the_optional_crate() -> None:
    """Cargo reads the manifest of an optional path dependency, maturin does not pack it."""
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    packed = config["tool"]["maturin"]["include"]
    folder = f"crates/{CRATE}"
    assert {"path": f"{folder}/Cargo.toml", "format": "sdist"} in packed
    assert {"path": f"{folder}/src/**/*", "format": "sdist"} in packed
    assert [entry for entry in packed if entry["format"] != "sdist"] == []


def test_every_build_of_the_whole_workspace_leaves_the_crate_out() -> None:
    builds = [
        (path.name, line.strip())
        for path in _BUILD_FILES
        for line in _WORKSPACE_BUILD.findall(path.read_text(encoding="utf-8"))
    ]
    assert len(builds) >= 8, builds
    assert [build for build in builds if f"--exclude {CRATE}" not in build[1]] == []


def test_the_clippy_hook_names_every_other_feature() -> None:
    """It cannot use ``--all-features``, so a new feature has to be added by hand."""
    hooks = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    entries = {
        hook["id"]: hook["entry"]
        for repo in hooks["repos"]
        for hook in repo["hooks"]
        if "entry" in hook
    }
    named = set(entries["cargo-clippy"].split("--features ")[1].split(","))
    declared = {
        f"{name}/{feature}" for name in MANIFESTS for feature in _manifest(name).get("features", {})
    }
    with_solver = {name for name in declared if name.endswith("/ode")}
    assert with_solver == {f"spectrafit-{c}/ode" for c in ("core", "models", "solver")}
    assert named == declared - with_solver


@pytest.mark.parametrize(
    ("file", "job"),
    [(".gitlab/30-test.yml", "test:rust:ode"), (".github/workflows/ci.yml", "ode-crate")],
)
def test_one_ci_job_builds_and_tests_the_crate(file: str, job: str) -> None:
    text = (ROOT / file).read_text(encoding="utf-8")
    for command in (CHECK, CHECK_PYTHON):
        assert text.count(command) == 1
        body = text.split(f"{job}:\n", 1)[1].split(command)[0]
        assert not re.search(r"^ {0,2}[\w:-]+:$(?=\n {2,4}(?:stage|runs-on):)", body, re.MULTILINE)


@pytest.mark.parametrize("crate", ["types", "models", "graph", "solver", "core", "ode"])
def test_the_ci_job_runs_when_a_crate_below_the_model_changes(crate: str) -> None:
    jobs = (ROOT / ".gitlab/30-test.yml").read_text(encoding="utf-8")
    job = jobs.split("test:rust:ode:\n", 1)[1].split(CHECK)[0]
    assert f"        - crates/spectrafit-{crate}/**/*\n" in job


def test_the_script_tests_the_crate_and_the_bindings() -> None:
    script = (ROOT / "scripts/check_ode_crate.sh").read_text(encoding="utf-8")
    assert "set -euo pipefail" in script
    assert "run_tests ci-ode -p spectrafit-ode --tests\n" in script
    assert "cargo test --locked -p spectrafit-ode --doc\n" in script
    for crate in ("models", "solver"):
        tested = (
            f"run_tests ci-ode-{crate} -p spectrafit-{crate} --features ode --test kinetic_ode\n"
        )
        assert tested in script
    assert "cargo clippy --locked -p spectrafit-core --features ode -- -D warnings\n" in script


def test_the_script_runs_the_python_tests_on_a_build_with_the_feature() -> None:
    """A build without it would skip the tests, so the script asks the bindings."""
    script = (ROOT / "scripts/check_ode_python.sh").read_text(encoding="utf-8")
    assert "set -euo pipefail" in script
    build = "maturin develop --release --features pyo3/extension-module,ode\n"
    asked = 'json.loads(_core.capabilities()).get("ode") is not True'
    tests = "tests/unit/spectrafit_core/test_kinetic_ode.py"
    assert 0 < script.index(build) < script.index(asked) < script.index(f"pytest -q {tests}")


def _reads_the_feature(nodes: list[ast.AST]) -> bool:
    """Whether the code, not a comment or a longer text, reads ``ode`` from the capabilities."""
    names = {node.attr for node in nodes if isinstance(node, ast.Attribute)}
    names |= {node.name for node in nodes if isinstance(node, ast.alias)}
    return "capabilities" in names and any(
        isinstance(node, ast.Constant) and node.value == "ode" for node in nodes
    )


def _imported(nodes: list[ast.AST]) -> set[str]:
    """Last part of the name of every imported module or object."""
    names = {node.name for node in nodes if isinstance(node, ast.alias)}
    names |= {node.module for node in nodes if isinstance(node, ast.ImportFrom) and node.module}
    return {name.rsplit(".", 1)[-1] for name in names}


def _files_that_need_the_feature(folder: Path) -> set[str]:
    """Test files that ask for the feature, themselves or through an import or a ``conftest.py``."""
    found: set[Path] = set()
    imports: dict[Path, set[str]] = {}
    for path in folder.rglob("*.py"):
        nodes = list(ast.walk(ast.parse(path.read_text(encoding="utf-8"))))
        imports[path] = _imported(nodes)
        if _reads_the_feature(nodes):
            found.add(path)
    size = 0
    while size < len(found):
        size = len(found)
        stems = {path.stem for path in found}
        folders = {path.parent for path in found if path.name == "conftest.py"}
        found |= {
            path
            for path, names in imports.items()
            if names & stems or not folders.isdisjoint(path.parents)
        }
    return {
        path.relative_to(folder).as_posix()
        for path in found
        if path.name.startswith("test_") or path.name.endswith("_test.py")
    }


@pytest.mark.parametrize(
    ("files", "need"),
    [
        ({"test_a.py": "ON = json.loads(_core.capabilities()).get('ode')"}, {"test_a.py"}),
        ({"sub/a_test.py": 'ON = json.loads(_core.capabilities())["ode"]'}, {"sub/a_test.py"}),
        (
            {
                "test_a.py": "from spectrafit_core._core import capabilities\nON = 'ode' in capabilities()",
            },
            {"test_a.py"},
        ),
        (
            {
                "helper.py": "ON = json.loads(_core.capabilities()).get('ode')",
                "test_a.py": "from tests.helper import ON",
                "test_b.py": "from test_a import case",
                "test_c.py": "import json",
            },
            {"test_a.py", "test_b.py"},
        ),
        (
            {
                "sub/conftest.py": "ON = json.loads(_core.capabilities()).get('ode')",
                "sub/test_a.py": "",
                "test_b.py": "",
            },
            {"sub/test_a.py"},
        ),
        ({"test_a.py": "# _core.capabilities()['ode']\nTEXT = \"capabilities()['ode']\""}, set()),
        ({"test_a.py": "ON = json.loads(_core.capabilities()).get('panic_probe')"}, set()),
    ],
)
def test_the_search_finds_every_way_to_ask(
    tmp_path: Path,
    files: dict[str, str],
    need: set[str],
) -> None:
    for name, source in files.items():
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(source, encoding="utf-8")
    assert _files_that_need_the_feature(tmp_path) == need


def test_the_script_runs_every_file_with_a_test_that_needs_the_feature() -> None:
    """Every other job skips such a test, so a file the script leaves out is tested nowhere."""
    script = (ROOT / "scripts/check_ode_python.sh").read_text(encoding="utf-8")
    command = script.split("uv run --no-sync pytest -q ", 1)[1].replace("\\\n", " ")
    report = " --junitxml=target/pytest-ode/junit.xml -o junit_family=xunit1\n"
    assert command.endswith(report)
    named = command.removesuffix(report).split()
    # A missing file, an option that leaves tests out and `file::test` all end up here.
    assert [word for word in named if not (ROOT / word).is_file()] == []
    need = {f"tests/{name}" for name in _files_that_need_the_feature(ROOT / "tests")}
    assert "tests/unit/spectrafit_core/test_kinetic_ode.py" in need
    assert need - set(named) == set()
    jobs = (ROOT / ".gitlab/30-test.yml").read_text(encoding="utf-8")
    job = jobs.split("test:rust:ode:\n", 1)[1].split(CHECK)[0]
    assert [name for name in sorted(need) if f"        - {name}\n" not in job] == []
