"""Properties of the sources that no run of the engine can show.

Each test reads files of the checkout: no success threshold on $r^2$, no
``success`` set outside the two places where a variable-projection solve
reports it, a generator factory without a catch-all arm, one wording of the
Python exception module and the floors the CI job and the lint job enforce.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CRATES = ROOT / "crates"
PACKAGE = ROOT / "python" / "spectrafit_core"
_SOFT_SUCCESS = re.compile(r"SOFT_SUCCESS_R2_FLOOR|accepted_at_r2")
_TEST_MODULE = re.compile(r"^#\[cfg\(test\)\]\n(?:#\[[^\n]*\]\n)*mod \w+ \{", re.MULTILINE)
_SETS_SUCCESS = re.compile(r"success: true\b|success = true\b")


def _product_lines(path: Path) -> list[str]:
    """Lines of a Rust file above its test module.

    A single item behind ``#[cfg(test)]``, as in ``dispatch.rs``, does not end the product code.
    """
    source = path.read_text(encoding="utf-8")
    return _TEST_MODULE.split(source, maxsplit=1)[0].splitlines()


def _product_sources() -> list[Path]:
    """Rust files of the crates that are not test files."""
    return [
        path
        for path in sorted(CRATES.glob("*/src/**/*.rs"))
        if "test" not in path.relative_to(CRATES).as_posix()
    ]


def test_no_fit_is_accepted_for_its_r_squared() -> None:
    files = [*CRATES.rglob("*.rs"), *PACKAGE.rglob("*.py")]
    assert len(files) > 50
    offenders = [
        str(path.relative_to(ROOT))
        for path in files
        if _SOFT_SUCCESS.search(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []


def test_only_the_two_projection_records_set_success_to_true() -> None:
    """Every other ``success`` comes from a driver or from the stationarity gate."""
    sites = [
        path.relative_to(CRATES).as_posix()
        for path in _product_sources()
        for line in _product_lines(path)
        if _SETS_SUCCESS.search(line) and not line.lstrip().startswith("//")
    ]
    assert sites == [
        "spectrafit-varpro/src/projected.rs",
        "spectrafit-varpro/src/solver.rs",
    ]


def test_the_product_lines_reach_the_last_function_before_the_test_module() -> None:
    lines = _product_lines(CRATES / "spectrafit-solver" / "src" / "dispatch.rs")
    assert any("fn finalize_varpro_result(" in line for line in lines)
    assert not any(line.startswith("mod tests") for line in lines)


def test_the_generator_factory_has_an_arm_per_algorithm_and_no_catch_all() -> None:
    """A new algorithm without an arm is then a compile error."""
    rng = (CRATES / "spectrafit-solver" / "src" / "rng.rs").read_text(encoding="utf-8")
    body = rng.split("fn make_rng(", 1)[1].split("\n}\n", 1)[0]
    types = (CRATES / "spectrafit-types" / "src" / "types.rs").read_text(encoding="utf-8")
    enum = types.split("pub enum RngAlgorithm {", 1)[1].split("\n}", 1)[0]
    variants = re.findall(r"^\s+([A-Z]\w*),", enum, flags=re.MULTILINE)
    assert variants
    assert re.findall(r"RngAlgorithm::(\w+) =>", body) == variants
    assert not re.search(r"(?m)^\s*(_|[a-z]\w*)\s*(if .*)?=>", body)


def test_the_exception_module_no_longer_mentions_a_plain_value_error() -> None:
    assert "plain ValueError" not in (PACKAGE / "exceptions.py").read_text(encoding="utf-8")


def _ci_file(name: str) -> str:
    path = ROOT / ".gitlab" / name  # publish-excluded-ok: skipped where the file is not shipped
    if not path.is_file():
        pytest.skip("the GitLab CI files are not part of this checkout")
    return path.read_text(encoding="utf-8")


def test_the_python_test_job_keeps_the_coverage_floor() -> None:
    job = _ci_file("30-test.yml").split("\ntest:python:pytest:", 1)[1]
    job = re.split(r"\n(?=\S)", job)[0]
    floors = re.findall(r"^[^#\n]*--cov-fail-under=(\d+)", job, flags=re.MULTILINE)
    assert [int(floor) for floor in floors] >= [94]
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert config["tool"]["coverage"]["report"]["fail_under"] >= 94


def test_the_rust_lint_job_denies_clippy_warnings() -> None:
    commands = [line.strip() for line in _ci_file("20-lint.yml").splitlines()]
    rest = "--exclude spectrafit-ode --all-targets -- -D warnings"
    assert f"cargo clippy --workspace {rest}" in commands
    # The crate left out there is linted in a job of its own.
    ode = (ROOT / "scripts/check_ode_crate.sh").read_text(encoding="utf-8")
    assert "cargo clippy --locked -p spectrafit-ode --all-targets -- -D warnings" in ode


@pytest.mark.parametrize(
    ("struct", "field", "value_type"),
    [
        ("FitResultSpec", "parameters", "ParameterResultSpec"),
        ("FitResultSpec", "components", "Vec<f64>"),
        ("ModelNodeSpec", "parameters", "ParameterSpec"),
    ],
)
def test_keyed_maps_of_the_wire_types_are_btreemaps(
    struct: str,
    field: str,
    value_type: str,
) -> None:
    """Key order is then the sorted order, in every process.

    A hash map iterates in an order that changes from run to run, so this
    cannot be shown reliably by looking at results.
    """
    types = (CRATES / "spectrafit-types" / "src" / "types.rs").read_text(encoding="utf-8")
    body = types.split(f"pub struct {struct} {{", 1)[1].split("\n}\n", 1)[0]
    declared = re.findall(rf"^\s*pub {field}: (.+),$", body, flags=re.MULTILINE)
    assert declared == [f"BTreeMap<String, {value_type}>"]
