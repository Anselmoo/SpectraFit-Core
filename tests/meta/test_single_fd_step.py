r"""Guard: every finite-difference step is taken from the lengths a kernel states.

Every kernel gives an exact derivative. The finite difference that checks them, and that a
future kernel without a formula may use, is ``crates/spectrafit-models/src/numdiff.rs``:
its step is $\epsilon^{1/3}$ times the length the kernel states
(``Model::feature_scales``). The solver's forward difference, used only for
``FitOptions(jacobian="finite_difference")``, takes its step from ``forward_step`` in the same file,
$\sqrt{\epsilon}$ times such a length. A step taken from the value of a parameter is wrong by many
widths for a narrow peak far from 0 and collapses at 0. These tests fail when such a step
reappears.

Test code of other crates is out of scope: it differences graphs, residuals and weight
functions, not kernels.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_CRATES = Path(__file__).resolve().parents[2] / "crates"

KERNEL_HELPER = "spectrafit-models/src/numdiff.rs"
KERNEL_CHECK = "spectrafit-models/src/testing.rs"
EIGEN_TEST = "spectrafit-models/tests/eigh_derivatives.rs"  # differences a matrix, no kernel
# Differences of solutions whose tolerance is far above rounding; the helper's step is too short for them.
SOLVED_TEST = "spectrafit-models/tests/kinetic_ode.rs"
DERIVED_CHECK = "spectrafit-models/src/derived.rs"  # its test uses the helper's step
# The two callers of `forward_step`: the check of where a tie has a value, and the Jacobian.
SOLVER = "spectrafit-solver/src/lm_problem.rs"
SOLVER_COLUMNS = "spectrafit-solver/src/finite_difference.rs"

# What a finite-difference step or quotient looks like in Rust.
_STEP = re.compile(
    r"""
      EPSILON\.(?:cbrt|sqrt)\(\)                        # the usual relative steps
    | \b(?:fd|forward)_step\(                           # the solver's rule
    | \d(?:\.\d+)?e-\d+(?:_f64)?\s*\*\s*[\w.\[\]]+\.abs\(\)\.max\(  # 1e-7 * p[i].abs().max(
    | \bf_(?:plus|minus)\b
    | -\s[^;/]*\)\s*/\s*\(2\.0\s*\*\s*(?:h|t|step|delta|eps)\)  # (a - b) / (2.0 * h)
    | \blet\s+(?:mut\s+)?h\w*\s*(?::\s*f64\s*)?=\s*\d(?:\.\d+)?e-\d+  # let h = 1e-6
    """,
    re.VERBOSE,
)


def _code(text: str) -> str:
    """Rust source without line comments."""
    return re.sub(r"//.*", "", text)


def _production(text: str) -> str:
    """Source without its trailing ``#[cfg(test)] mod tests { ... }``."""
    return re.split(r"#\[cfg\(test\)\]\s*(?:#\[[^\]]*\]\s*)*mod \w+ \{", text, maxsplit=1)[0]


def _is_test_file(relative: str) -> bool:
    """Integration tests, and unit tests kept in a file of their own."""
    return "/tests/" in relative or "/benches/" in relative or relative.endswith("tests.rs")


def _files_with_a_step(sources: dict[str, str]) -> set[str]:
    """Files whose checked code holds a finite-difference step.

    The kernel crate is checked with its unit tests, every other crate without them.
    """
    found = set()
    for relative, text in sources.items():
        if relative.startswith("spectrafit-models/"):
            checked = _code(text)
        elif _is_test_file(relative):
            continue
        else:
            checked = _code(_production(text))
        if _STEP.search(checked):
            found.add(relative)
    return found


@pytest.fixture(scope="module")
def sources() -> dict[str, str]:
    """Every Rust file of the workspace, by its path below ``crates/``."""
    return {
        path.relative_to(_CRATES).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(_CRATES.rglob("*.rs"))
        if "target" not in path.parts
    }


def test_the_only_steps_are_those_of_the_helper(sources: dict[str, str]) -> None:
    assert _files_with_a_step(sources) == {
        KERNEL_HELPER,
        KERNEL_CHECK,
        DERIVED_CHECK,
        EIGEN_TEST,
        SOLVED_TEST,
        SOLVER,
        SOLVER_COLUMNS,
    }


def test_the_solver_takes_its_steps_from_the_kernels_lengths(sources: dict[str, str]) -> None:
    """No size of a parameter, and no minimum, enters the length of a step."""
    solver = "".join(_code(_production(sources[file])) for file in (SOLVER, SOLVER_COLUMNS))
    calls = re.findall(r"\bforward_step\((\w+),", solver)
    assert calls == ["length", "length"]
    assert solver.count("feature_scales(values)") == 2
    helper = _code(sources[KERNEL_HELPER]).split("#[cfg(test)]")[0]
    body = helper.split("fn forward_step(")[1].split("\n}")[0]
    assert re.findall(r"^ *(relative .*)$", body, re.MULTILINE) == [
        "relative * offset.sqrt() * length",
        "relative * length",
    ]


def test_the_step_takes_no_parameter_value(sources: dict[str, str]) -> None:
    """The kernel step is the relative step times a length, with no minimum."""
    helper = _code(sources[KERNEL_HELPER])
    assert re.search(r"relative_step\(\) \* scales\[j\]", helper)
    check = _code(_production(sources[KERNEL_CHECK]))
    assert "representable_step(p, t * l * u)" in check
    assert ".max(1.0)" not in helper.split("#[cfg(test)]")[0]
    assert "EPSILON" not in check


def test_no_kernel_overrides_the_jacobian_wrapper(sources: dict[str, str]) -> None:
    """``Model::jacobian`` is the trait's wrapper, so a kernel has one derivative.

    The cases that must not compile are left out: they are incomplete on purpose.
    """
    kernels = 0
    for relative, text in sources.items():
        if relative.startswith("spectrafit-models/tests/ui/"):
            continue
        for block in re.split(r"(?=\bimpl(?:<[^>]*>)? Model for )", _code(text))[1:]:
            body = re.split(r"\n}", block, maxsplit=1)[0]
            kernels += 1
            assert not re.search(r"\bfn jacobian\s*\(", body), relative
            assert re.search(r"\bfn jacobian_into\s*\(", body), relative
            assert re.search(r"\bfn feature_scales\s*\(", body), relative
    assert kernels >= 38


@pytest.mark.parametrize(
    "line",
    [
        "let h = 1e-7_f64 * params[i].abs().max(1e-7);",
        "let h = 1e-6;",
        "(f_plus - f_base) / width",
        "let h = f64::EPSILON.cbrt() * p;",
        "let d = (m.eval(x, &a) - m.eval(x, &b)) / (2.0 * h);",
        "let h = fd_step(p, 1.0, FdScheme::Central);",
    ],
)
def test_the_guard_sees_each_kind_of_step(line: str) -> None:
    kernel = f"impl Model for X {{\n    fn jacobian_into() {{ {line} }}\n}}\n"
    assert _files_with_a_step({"spectrafit-models/src/x.rs": kernel}) == {
        "spectrafit-models/src/x.rs",
    }
    assert _files_with_a_step({"spectrafit-graph/src/x.rs": kernel}) == {
        "spectrafit-graph/src/x.rs",
    }
    in_test = "#[cfg(test)]\nmod tests {\n" + kernel + "}\n"
    assert not _files_with_a_step({"spectrafit-graph/src/x.rs": in_test})
