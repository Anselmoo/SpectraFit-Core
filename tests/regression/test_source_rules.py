r"""Static rules on the Rust sources and the tests.

- No trace of the approximate Faddeeva function that ``true_voigt`` once used.
- The covariance is not computed from the normal equations: in the post-fit
  code and the VarPro driver $J^\mathsf{T} J$ is formed only for the condition
  number.
- ``global.rs`` builds no map and formats no key, and the functions behind a parameter
  update and a Jacobian copy nothing. The unit tests of the solver crate count the
  allocations.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_CRATES = _ROOT / "crates"

_APPROXIMATION = re.compile(r"Hui|HAW|1e-6 accuracy|puruspe|RTOL_FADDEEVA")
_SUFFIXES = {".rs", ".py", ".pyi", ".toml", ".json", ".md"}

_MAP = re.compile(r"build_flat|HashMap|format!")
_ALLOCATING = re.compile(r"format!|HashMap|String::|\.clone\(\)")
_HOT = ("apply_tied", "write_tied_into", "jacobian_into")
_COVARIANCE_SOURCES = (
    "spectrafit-solver/src/robust_noise.rs",
    "spectrafit-solver/src/postfit.rs",
    "spectrafit-varpro/src/solver.rs",
)


def _production(source: str) -> str:
    """Rust source up to its ``mod tests``, without line comments."""
    head = re.split(r"#\[cfg\(test\)\]\s*(?:#\[[^\]]*\]\s*)*mod \w+ \{", source, maxsplit=1)[0]
    return re.sub(r"//.*", "", head)


def _gram_users(source: str) -> list[str]:
    """The enclosing function of every ``transpose() * `` in ``source``."""
    users: list[str] = []
    current = ""
    for line in _production(source).splitlines():
        if found := re.match(r"\s*(?:pub(?:\([^)]*\))?\s+)?fn (\w+)", line):
            current = found.group(1)
        if "transpose() * " in line:
            users.append(current)
    return users


def _approximation_hits(files: list[Path]) -> list[str]:
    hits: list[str] = []
    for path in files:
        text = path.read_text(encoding="utf-8", errors="ignore")
        hits.extend(
            f"{path.relative_to(_ROOT)}:{n}: {line.strip()[:80]}"
            for n, line in enumerate(text.splitlines(), start=1)
            if _APPROXIMATION.search(line)
        )
    return hits


def test_no_approximate_faddeeva_remains() -> None:
    files = [
        path
        for top in ("crates", "python", "tests")
        for path in sorted((_ROOT / top).rglob("*"))
        if path.suffix in _SUFFIXES
        and path.is_file()
        and path != Path(__file__).resolve()
        and not {"target", "__pycache__"} & set(path.parts)
    ]
    assert len(files) > 100
    assert _approximation_hits(files) == []


def test_the_approximation_pattern_sees_its_own_names() -> None:
    assert _approximation_hits([Path(__file__).resolve()])


@pytest.mark.parametrize("relative", _COVARIANCE_SOURCES)
def test_no_covariance_or_condition_number_is_taken_from_the_normal_equations(
    relative: str,
) -> None:
    source = (_CRATES / relative).read_text(encoding="utf-8")
    assert _gram_users(source) == []
    assert "from_gram" not in _production(source)


def test_the_gram_rule_sees_a_covariance_from_the_normal_equations() -> None:
    planted = "fn faer_cov_from_gram(j: Mat) -> Mat {\n    inverse(j.transpose() * j)\n}\n"
    assert _gram_users(planted) == ["faer_cov_from_gram"]


def _callers(source: str, name: str) -> list[str]:
    """The enclosing function of every production call of ``name`` in ``source``."""
    callers, current = [], ""
    for line in _production(source).splitlines():
        if found := re.match(r"\s*(?:pub(?:\([^)]*\))?\s+)?fn (\w+)", line):
            current = found.group(1)
        elif re.search(rf"\b{name}\(", line):
            callers.append(current)
    return callers


def test_every_solver_takes_its_covariance_from_one_function() -> None:
    """``lm``, ``varpro`` and an ``irls`` fit with several noise scales, each at one place."""
    sources = sorted((_CRATES / "spectrafit-solver/src").glob("*.rs"))
    callers = [
        caller
        for path in sources
        for caller in _callers(path.read_text(encoding="utf-8"), "jacobian_covariance_of")
        if path.name != "covariance.rs" and not path.name.endswith("_tests.rs")
    ]
    assert sorted(callers) == [
        "compute_covariance_and_condition",
        "robust_covariance",
        "varpro_standard_errors",
    ]
    varpro = (_CRATES / "spectrafit-varpro/src/solver.rs").read_text(encoding="utf-8")
    assert "covariance: None" in _production(varpro)


def test_the_source_of_the_global_search_names_no_map_and_formats_nothing() -> None:
    source = (_CRATES / "spectrafit-solver/src/global.rs").read_text(encoding="utf-8")
    production = _production(source)
    assert "fn search_cost" in production
    assert not _MAP.search(production)


def test_the_map_rule_sees_a_map_before_the_test_module() -> None:
    planted = "fn search_cost() {\n    let m = HashMap::new();\n}\n#[cfg(test)]\nmod tests {}\n"
    assert _MAP.search(_production(planted))


def _bodies(source: str, name: str) -> list[str]:
    """The bodies of every production ``fn name`` in ``source``, braces matched."""
    text = _production(source)
    bodies: list[str] = []
    for found in re.finditer(rf"\bfn {name}\b", text):
        start = text.index("{", found.end())
        depth, end = 0, start
        for end in range(start, len(text)):
            depth += {"{": 1, "}": -1}.get(text[end], 0)
            if depth == 0:
                break
        bodies.append(text[start : end + 1])
    return bodies


@pytest.mark.parametrize("name", _HOT)
def test_the_tied_hot_path_copies_nothing(name: str) -> None:
    solver = _CRATES / "spectrafit-solver/src"
    files = (solver / "lm_problem.rs", solver / "finite_difference.rs")
    bodies = [body for file in files for body in _bodies(file.read_text(encoding="utf-8"), name)]
    assert len(bodies) == 1
    assert len(bodies[0]) > 200
    assert not _ALLOCATING.search(bodies[0])


def test_the_hot_path_rule_sees_a_copy_of_the_parameter_map() -> None:
    planted = (
        "fn apply_tied(&self) {\n    if a { b(); }\n    let flat = self.all_params.clone();\n}\n"
    )
    (body,) = _bodies(planted, "apply_tied")
    assert _ALLOCATING.search(body)
