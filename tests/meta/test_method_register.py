"""Tests for scripts/check_method_register.py, the check of the register of numerical methods.

A small repository with one crate, one Python package and a complete register passes. Each
rule of the script then has a change of it that must fail. Beside that, the register
of this repository must pass.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check_method_register.py"
sys.path.insert(0, str(ROOT / "scripts"))

import check_method_register as gate

SOLVER = "crates/spectrafit-solver/src/dispatch.rs"
IRLS = "crates/spectrafit-solver/src/irls.rs"
WIRE = "python/spectrafit_core/wire.py"
ORACLE = "tests/test_oracle.py"

FILES = {
    SOLVER: """\
/// A comment that names fn only_in_a_comment() {}.
pub enum Solver {
    /// The default.
    Lm,
    #[allow(dead_code)]
    Trf { delta: f64 },
}
pub fn solve() { let _ = "fn only_in_a_string() {}"; }
#[cfg(test)]
mod tests {
    fn helper() {}
    #[test]
    fn against_closed_form() {}
    #[test]
    #[ignore]
    fn too_slow() {}
}
""",
    IRLS: "pub enum WeightFn { Huber(f64) }\nimpl WeightFn { pub fn weight(&self) {} }\n",
    WIRE: "def decode() -> None:\n    pass\n",
    ORACLE: "def helper() -> None:\n    pass\n\n\ndef test_against_scipy() -> None:\n    pass\n",
}

REGISTER = f"""\
[[method]]
id = "lm"
title = "Levenberg-Marquardt"
reference = "A. Author, Journal 1, 1-2 (1978)"
doi = "10.1234/abc"
reference_status = "verified"
implementation = "{SOLVER}::solve"
oracle_test = "{SOLVER}::tests::against_closed_form"
licence = "MIT"
oracle_licence = "MIT"
notes = "None."
variants = ["Solver::Lm", "Solver::Trf"]

[[method]]
id = "irls"
title = "Robust fit"
reference = "Own rule."
doi = ""
reference_status = "no-doi"
implementation = "{IRLS}::WeightFn::weight"
oracle_test = "{ORACLE}::test_against_scipy"
licence = "MIT"
oracle_licence = "MIT"
notes = "None."
variants = ["WeightFn::Huber"]

[[exempt]]
path = "{WIRE}"
reason = "Decoding of the output."
"""


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A repository that passes, with its files in the git index."""
    for name, text in (FILES | {gate.REGISTER: REGISTER}).items():
        _write(tmp_path, name, text)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    _track(tmp_path)
    return tmp_path


def _write(repo: Path, name: str, text: str) -> None:
    path = repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _track(repo: Path) -> None:
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)


def _replace(repo: Path, name: str, old: str, new: str) -> None:
    text = (repo / name).read_text(encoding="utf-8")
    assert text.count(old) == 1, old
    _write(repo, name, text.replace(old, new))


def _failures(repo: Path, capsys: pytest.CaptureFixture[str]) -> list[str]:
    """Run the check, which must fail, and return what it reports."""
    assert gate.main(repo) == 1
    lines = capsys.readouterr().err.splitlines()
    return [line.strip() for line in lines if line.startswith("  ")]


def test_the_register_of_this_repository_is_complete() -> None:
    done = subprocess.run(
        [sys.executable, str(SCRIPT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("method-register: OK, ")


def test_a_complete_register_passes(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert gate.main(repo) == 0
    assert capsys.readouterr().out == "method-register: OK, 2 methods, 1 exemptions\n"


@pytest.mark.parametrize(
    "path",
    [
        "crates/spectrafit-solver/src/new.rs",
        "crates/spectrafit-solver/src/deep/new.rs",
        "crates/another/src/lib.rs",
        "python/spectrafit_core/new.py",
        "python/spectrafit_core/deep/new.py",
    ],
)
def test_a_new_source_file_needs_an_entry(
    repo: Path,
    capsys: pytest.CaptureFixture[str],
    path: str,
) -> None:
    _write(repo, path, "")
    assert _failures(repo, capsys) == [f"{path} has no [[method]] entry and no [[exempt]] entry"]


@pytest.mark.parametrize(
    "path",
    [
        "crates/spectrafit-solver/tests/new.rs",
        "crates/spectrafit-solver/src/new.c",
        "fuzz/src/lib.rs",
        "python/oracles/new.py",
        "scripts/new.py",
        "web/src/new.ts",
    ],
)
def test_a_file_out_of_scope_needs_no_entry(repo: Path, path: str) -> None:
    _write(repo, path, "")
    assert gate.main(repo) == 0


def test_a_file_of_a_test_module_needs_no_entry(repo: Path) -> None:
    _replace(repo, IRLS, "pub enum", "#[cfg(test)]\nmod cases;\npub enum")
    _write(repo, "crates/spectrafit-solver/src/irls/cases.rs", "fn f() {}")
    assert gate.main(repo) == 0


@pytest.mark.parametrize(
    ("path", "old", "new", "variant"),
    [
        (SOLVER, "    Lm,", "    Lm,\n    Bfgs,", "Solver::Bfgs"),
        (IRLS, "Huber(f64)", "Huber(f64), Welsch { c: f64 }", "WeightFn::Welsch"),
    ],
)
def test_a_new_variant_needs_an_entry(
    repo: Path,
    capsys: pytest.CaptureFixture[str],
    path: str,
    old: str,
    new: str,
    variant: str,
) -> None:
    _replace(repo, path, old, new)
    assert _failures(repo, capsys) == [f"{variant} is in the variants of no [[method]] entry"]


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("pub fn solve() {", "pub fn solve(other: u8) { other();"),
        ("pub enum Solver {", "pub enum Old { Dogleg }\npub enum Solver {"),
    ],
)
def test_a_replacement_of_the_same_name_is_not_seen(repo: Path, old: str, new: str) -> None:
    """This is a limit that the documentation of the script states."""
    _replace(repo, SOLVER, old, new)
    assert gate.main(repo) == 0


def test_an_enum_that_was_renamed_is_reported(
    repo: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _replace(repo, SOLVER, "enum Solver", "enum Method")
    assert _failures(repo, capsys) == [
        f"no variant of Solver found: {SOLVER} does not define Solver",
        "lm: stale variant: Solver::Lm",
        "lm: stale variant: Solver::Trf",
    ]


@pytest.mark.parametrize(
    ("old", "new", "problem"),
    [
        ("::solve", "::gone", f"lm: implementation: {SOLVER} does not define gone"),
        (
            "::solve",
            "::only_in_a_comment",
            f"lm: implementation: {SOLVER} does not define only_in_a_comment",
        ),
        (
            "::solve",
            "::only_in_a_string",
            f"lm: implementation: {SOLVER} does not define only_in_a_string",
        ),
        (
            "::solve",
            "::tests::helper",
            f"lm: implementation: {SOLVER}::tests::helper is not product code",
        ),
        (
            "::tests::against_closed_form",
            "::against_closed_form",
            f"lm: oracle_test: {SOLVER} does not define against_closed_form",
        ),
        (
            "::tests::against_closed_form",
            "::tests::helper",
            f"lm: oracle_test: {SOLVER}::tests::helper is not a test that runs",
        ),
        (
            "::tests::against_closed_form",
            "::tests::too_slow",
            f"lm: oracle_test: {SOLVER}::tests::too_slow is not a test that runs",
        ),
        (
            "::test_against_scipy",
            "::helper",
            f"irls: oracle_test: {ORACLE}::helper is not a test that runs",
        ),
        (
            "::test_against_scipy",
            "::test_gone",
            f"irls: oracle_test: {ORACLE} does not define test_gone",
        ),
        (
            '"WeightFn::Huber"',
            '"WeightFn::Huber", "Solver::Old"',
            "irls: stale variant: Solver::Old",
        ),
    ],
)
def test_a_wrong_name_in_the_register_fails(
    repo: Path,
    capsys: pytest.CaptureFixture[str],
    old: str,
    new: str,
    problem: str,
) -> None:
    _replace(repo, gate.REGISTER, old, new)
    assert _failures(repo, capsys) == [problem]


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (
            "    #[test]\n    fn against",
            "    #[cfg_attr(slow, ignore)]\n    #[test]\n    fn against",
        ),
        (
            "    #[test]\n    fn against",
            "    #[cfg_attr(not(slow), cfg(slow))]\n    #[test]\n    fn against",
        ),
        ("    #[test]\n    fn against", "    #[test]\n    #[cfg(any())]\n    fn against"),
        (
            "    #[test]\n    fn against",
            '    #[cfg(feature = "slow")]\n    #[test]\n    fn against',
        ),
        (
            "    #[test]\n    fn against",
            '    #[cfg(feature = "testing")]\n    #[test]\n    fn against',
        ),
        ("    #[test]\n    fn against", "    #[cfg(not(test))]\n    #[test]\n    fn against"),
        ("#[cfg(test)]", "#[cfg(all(test, unix))]"),
        ("#[cfg(test)]", "#[cfg(test)]\n#[cfg(any())]"),
        ("mod tests {", "mod tests {\n    #![cfg(any())]"),
        ("/// A comment", '#![cfg(feature = "slow")]\n/// A comment'),
    ],
)
def test_an_oracle_under_a_condition_fails(
    repo: Path,
    capsys: pytest.CaptureFixture[str],
    old: str,
    new: str,
) -> None:
    _replace(repo, SOLVER, old, new)
    problem = f"lm: oracle_test: {SOLVER}::tests::against_closed_form is not a test that runs"
    assert problem in _failures(repo, capsys)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("#[cfg(test)]", '#[cfg(any(test, feature = "slow"))]'),
        ("#[cfg(test)]", "#[cfg(all(test, not(not(test))))]"),
        (
            "    #[test]\n    fn against",
            "    #[cfg_attr(slow, inline)]\n    #[test]\n    fn against",
        ),
        ("fn helper() {}", "#[cfg(any())]\n    fn helper() {}"),
        ("pub fn solve", '#[cfg(any(test, feature = "testing"))]\npub fn solve'),
        ("pub fn solve", "#[cfg(not(test))]\npub fn solve"),
    ],
)
def test_a_condition_that_holds_passes(repo: Path, old: str, new: str) -> None:
    _replace(repo, SOLVER, old, new)
    assert gate.main(repo) == 0


@pytest.mark.parametrize(
    "condition",
    [
        '#[cfg(feature = "slow")]',
        "#[cfg(any())]",
        "#[cfg(unix)]",
        "#[cfg_attr(unix, cfg(any()))]",
    ],
)
def test_an_implementation_under_a_condition_fails(
    repo: Path,
    capsys: pytest.CaptureFixture[str],
    condition: str,
) -> None:
    _replace(repo, SOLVER, "pub fn solve", f"{condition}\npub fn solve")
    (problem,) = _failures(repo, capsys)
    assert problem.startswith(f"lm: implementation: {SOLVER}::solve stands under a condition ")


@pytest.mark.parametrize(
    ("module", "passes"),
    [
        ("#[cfg(test)]\nmod cases;", True),
        ("#[cfg(test)]\n#[cfg(any())]\nmod cases;", False),
        ("#[cfg(unix)]\nmod cases;", False),
        ("#[cfg(unix)]\nmod cases;\n#[cfg(not(unix))]\nmod cases;", False),
        ("#[cfg(unix)]\nmod cases;\nmod cases;", False),
        ("macro_rules! load { () => { mod cases; } }", False),
    ],
)
def test_a_condition_on_the_module_of_a_file_counts_for_the_file(
    repo: Path,
    capsys: pytest.CaptureFixture[str],
    module: str,
    passes: bool,
) -> None:
    """Also through a file between them; of two modules with the name, both count."""
    source = "crates/spectrafit-solver/src"
    _write(repo, f"{source}/lib.rs", f"mod dispatch; mod irls;\n{module}\n")
    _write(repo, f"{source}/cases.rs", "mod deep;")
    _write(repo, f"{source}/cases/deep.rs", "#[test]\nfn against_scipy() {}")
    oracle = f"{source}/cases/deep.rs::against_scipy"
    _replace(repo, gate.REGISTER, f"{ORACLE}::test_against_scipy", oracle)
    exempt = [f"{source}/lib.rs"]
    if "test" not in module:
        exempt += [f"{source}/cases.rs", f"{source}/cases/deep.rs"]
    with (repo / gate.REGISTER).open("a", encoding="utf-8") as register:
        for path in exempt:
            register.write(f'\n[[exempt]]\npath = "{path}"\nreason = "None."\n')
    if passes:
        assert gate.main(repo) == 0
    else:
        assert _failures(repo, capsys) == [
            f"irls: oracle_test: {oracle} is not a test that runs",
        ]


@pytest.mark.parametrize(
    "decorator",
    ["@pytest.fixture", "@fixture", "@pytest.fixture(scope='module')", "@asyncio.fixture()"],
)
def test_a_fixture_is_no_oracle(
    repo: Path,
    capsys: pytest.CaptureFixture[str],
    decorator: str,
) -> None:
    _replace(repo, ORACLE, "def test_against", f"@other\n{decorator}\ndef test_against")
    assert _failures(repo, capsys) == [
        f"irls: oracle_test: {ORACLE}::test_against_scipy is not a test that runs",
    ]


def test_another_decorator_is_no_fixture(repo: Path) -> None:
    _replace(repo, ORACLE, "def test_against", "@pytest.mark.usefixtures('a')\ndef test_against")
    assert gate.main(repo) == 0


@pytest.mark.parametrize(
    ("load", "form"),
    [
        ('include!("other.rs");', "include!"),
        ('const A: u8 = std::include!("../../other.in");', "include!"),
        ('#[path = "../../../other.rs"]\nmod other;', "#[path]"),
        ('#[cfg_attr(unix, path = "other.rs")]\nmod other;', "#[path]"),
    ],
)
def test_code_from_another_place_fails(
    repo: Path,
    capsys: pytest.CaptureFixture[str],
    load: str,
    form: str,
) -> None:
    _replace(repo, IRLS, "pub enum", f"// first\n{load}\npub enum")
    assert _failures(repo, capsys) == [f"{IRLS}:2: loads code by {form}, which is not covered"]


@pytest.mark.parametrize(
    "load",
    [
        'const A: &str = include_str!("a.json"); const B: &[u8] = include_bytes!("b.bin");',
        '// include!("other.rs");',
        '#[cfg(test)]\n#[path = "../tests/common.rs"]\nmod common;',
        '#[path = "../tests/common.rs"]\n#[cfg(test)]\nmod common;',
        '#[cfg(test)]\nmod cases { include!("cases.rs"); }',
        "#[cfg_attr(unix, path::marker)]\nfn marked() {}",
    ],
)
def test_data_and_test_code_from_another_place_pass(repo: Path, load: str) -> None:
    _replace(repo, IRLS, "pub enum", f"{load}\npub enum")
    assert gate.main(repo) == 0


def test_a_missing_file_fails(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (repo / ORACLE).unlink()
    (problem,) = _failures(repo, capsys)
    assert problem.startswith(f"irls: oracle_test: {ORACLE} cannot be read: ")


def test_a_python_file_with_a_syntax_error_fails(
    repo: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write(repo, ORACLE, "def test_against_scipy(:")
    (problem,) = _failures(repo, capsys)
    assert problem.startswith(f"irls: oracle_test: {ORACLE} cannot be read: ")


def test_an_implementation_outside_of_the_covered_files_fails(
    repo: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write(repo, "python/oracles/fit.py", "def fit() -> None: ...\n")
    _replace(repo, gate.REGISTER, f"{SOLVER}::solve", "python/oracles/fit.py::fit")
    assert _failures(repo, capsys) == [
        "lm: implementation: python/oracles/fit.py::fit is not product code",
        f"{SOLVER} has no [[method]] entry and no [[exempt]] entry",
    ]


@pytest.mark.parametrize(
    "field",
    [
        "title",
        "reference",
        "doi",
        "reference_status",
        "implementation",
        "oracle_test",
        "licence",
        "oracle_licence",
        "notes",
    ],
)
def test_a_missing_field_fails(
    repo: Path,
    capsys: pytest.CaptureFixture[str],
    field: str,
) -> None:
    lines = REGISTER.splitlines(keepends=True)
    del lines[next(i for i, line in enumerate(lines) if line.startswith(f"{field} ="))]
    _write(repo, gate.REGISTER, "".join(lines))
    assert _failures(repo, capsys) == [f"[[method]] number 1 (lm): {field}: Field required"]


@pytest.mark.parametrize(
    ("old", "new", "problem"),
    [
        ('"10.1234/abc"', '""', "a verified reference needs a doi"),
        ('"10.1234/abc"', '"see the paper"', "a verified reference needs a doi"),
        ('"verified"', '"unverified"', "doi must be empty for the status unverified"),
        ('"verified"', '"no-doi"', "doi must be empty for the status no-doi"),
        ('"verified"', '"checked"', "[[method]] number 1 (lm): reference_status: "),
        ('"A. Author, Journal 1, 1-2 (1978)"', '" "', "[[method]] number 1 (lm): reference: "),
        ('id = "lm"', 'id = "L M"', "[[method]] number 1 (L M): id: "),
        (f'"{SOLVER}::solve"', f'"{SOLVER}"', "is not of the form"),
        (f'"{SOLVER}::solve"', '"/etc/a.rs::solve"', "must be relative"),
        (f'"{SOLVER}::solve"', '"crates/../a.rs::solve"', "must be relative"),
        ('reason = "Decoding of the output."', "", f"[[exempt]] number 1 ({WIRE}): reason: "),
        ('reason = "Decoding of the output."', 'reason = "a\\nb"', f"[[exempt]] number 1 ({WIRE})"),
        ("[[exempt]]", "[[exempted]]", "exempted: Extra inputs are not permitted"),
        ("[[exempt]]", "[[exempt]", "cannot read the register: "),
    ],
)
def test_a_malformed_entry_fails(
    repo: Path,
    capsys: pytest.CaptureFixture[str],
    old: str,
    new: str,
    problem: str,
) -> None:
    _replace(repo, gate.REGISTER, old, new)
    (reported,) = _failures(repo, capsys)
    assert problem in reported


def test_a_missing_register_fails(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (repo / gate.REGISTER).unlink()
    (problem,) = _failures(repo, capsys)
    assert problem.startswith("cannot read the register: ")


def test_a_duplicate_id_fails(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _replace(repo, gate.REGISTER, 'id = "irls"', 'id = "lm"')
    assert _failures(repo, capsys) == ["duplicate id 'lm': 2 times"]


@pytest.mark.parametrize(
    ("path", "problems"),
    [
        (WIRE, [f"duplicate exemption '{WIRE}': 2 times"]),
        (SOLVER, [f"{SOLVER} is exempt and also part of an entry"]),
        ("python/gone.py", ["stale exemption: python/gone.py is not a covered file"]),
        (ORACLE, [f"stale exemption: {ORACLE} is not a covered file"]),
    ],
)
def test_a_wrong_exemption_fails(
    repo: Path,
    capsys: pytest.CaptureFixture[str],
    path: str,
    problems: list[str],
) -> None:
    _write(repo, gate.REGISTER, f'{REGISTER}\n[[exempt]]\npath = "{path}"\nreason = "None."\n')
    assert _failures(repo, capsys) == problems


@pytest.mark.parametrize(
    ("path", "problem"),
    [
        (WIRE, f"{WIRE} is exempt and also part of an entry"),
        ("python/gone.py", "lm: stale extra file: python/gone.py is not a covered file"),
    ],
)
def test_a_wrong_extra_file_fails(
    repo: Path,
    capsys: pytest.CaptureFixture[str],
    path: str,
    problem: str,
) -> None:
    _replace(repo, gate.REGISTER, 'title = "Lev', f'extra_files = ["{path}"]\ntitle = "Lev')
    assert _failures(repo, capsys) == [problem]


def test_an_extra_file_is_covered_by_its_entry(repo: Path) -> None:
    path = "crates/spectrafit-solver/src/step.rs"
    _write(repo, path, "")
    _replace(repo, gate.REGISTER, 'title = "Lev', f'extra_files = ["{path}"]\ntitle = "Lev')
    assert gate.main(repo) == 0


@pytest.mark.parametrize(
    ("text", "line"),
    [
        ("// From Numerical Recipes, 3rd ed.\n", 1),
        ("//\n// see numerical\n//! recipes in C\n", 2),
        ("// W. H. Press, S. A. Teukolsky\n", 1),
    ],
)
def test_the_book_as_a_source_fails(
    repo: Path,
    capsys: pytest.CaptureFixture[str],
    text: str,
    line: int,
) -> None:
    path = "python/oracles/gammln.py"
    _write(repo, path, text)
    assert gate.main(repo) == 0, "an untracked file is not read"
    capsys.readouterr()
    _track(repo)
    (problem,) = _failures(repo, capsys)
    assert problem.startswith(f"{path}:{line}: names ")


def test_words_like_the_title_are_no_finding(repo: Path) -> None:
    _write(repo, "python/oracles/a.py", "# numerical methods; recipes for a numerical test\n")
    _track(repo)
    assert gate.main(repo) == 0


@pytest.mark.parametrize(
    ("source", "names"),
    [
        ("fn a() { fn inner() {} }", ["a"]),
        ("impl<T: Into<f64>> Curve for Kernel<'_, T> { fn value(&self) {} }", ["Kernel::value"]),
        ("impl fmt::Display for a::Kind where u8: Copy { fn fmt() {} }", ["Kind::fmt"]),
        ("trait T { fn declared(&self); fn given(&self) {} }", ["T", "T::declared", "T::given"]),
        ("mod a { pub mod b { const C: [u8; 2] = [1, 2]; } }", ["a", "a::b", "a::b::C"]),
        ("static mut S: u8 = 1; type U = u8; pub(crate) struct P(u8);", ["S", "U", "P"]),
        ("const fn f() {} async fn g() {}", ["f", "g"]),
        ("enum E { A, B(u8, u8), C { d: u8 }, D = 4 }", ["E", "E::A", "E::B", "E::C", "E::D"]),
        ('// fn a() {}\n/* fn b() {} */ const S: &str = r#"fn c() {}"#;', ["S"]),
        ("use a::{b, c}; mod elsewhere;", ["elsewhere"]),
    ],
)
def test_rust_definitions(source: str, names: list[str]) -> None:
    assert [item.name for item in gate.rust_definitions(source)] == names


def test_python_definitions_of_a_test_file() -> None:
    source = (
        "def test_a(): ...\nasync def test_b(): ...\ndef helper(): ...\n"
        "class TestC:\n    def test_d(self): ...\n    def helper(self): ...\n"
        "class Other:\n    def test_e(self): ...\n"
        "def outer():\n    def test_f(): ...\nNAME = 'def test_g(): ...'\n"
    )
    found = gate.python_definitions(source)
    assert [item.name for item in found if item.runs_as_test] == [
        "test_a",
        "test_b",
        "TestC::test_d",
    ]
    assert {"TestC::helper", "Other::test_e", "outer"} <= {item.name for item in found}
    assert not any(item.name in {"test_f", "test_g", "NAME"} for item in found)
    assert not any(item.runs_as_test for item in gate.python_definitions(source, collected=False))


_NAME = st.from_regex(r"[a-z][a-z0-9_]{0,8}x", fullmatch=True)
_WRAPPERS: list[tuple[Callable[[str], str], bool, bool]] = [
    (lambda name: f"fn {name}() {{}}", True, False),
    (lambda name: f"#[test]\nfn {name}() {{}}", True, True),
    (lambda name: f"#[test]\n#[should_panic]\nfn {name}() {{}}", True, True),
    (lambda name: f"#[ignore]\n#[test]\nfn {name}() {{}}", True, False),
    (lambda name: f"// fn {name}() {{}}", False, False),
    (lambda name: f"/* #[test] fn {name}() {{}} */", False, False),
    (lambda name: f'const S: &str = "fn {name}() {{}}";', False, False),
]


@given(st.dictionaries(_NAME, st.sampled_from(_WRAPPERS), max_size=8))
def test_only_code_defines_a_name(
    items: dict[str, tuple[Callable[[str], str], bool, bool]],
) -> None:
    """Whatever stands before and after an item, it is found once and with its role."""
    source = "\n".join(wrap(name) for name, (wrap, _, _) in items.items())
    found = [item for item in gate.rust_definitions(source) if item.name != "S"]
    assert [item.name for item in found] == [n for n, (_, defined, _) in items.items() if defined]
    assert [item.name for item in found if item.runs_as_test] == [
        name for name, (_, _, runs) in items.items() if runs
    ]


_PREDICATE = st.recursive(
    st.sampled_from(["test", "unix", 'feature = "slow"']),
    lambda inner: st.one_of(
        inner.map("not({})".format),
        st.tuples(st.sampled_from(["all", "any"]), st.lists(inner, max_size=3)).map(
            lambda call: f"{call[0]}({', '.join(call[1])})",
        ),
    ),
    max_leaves=6,
)


def _values(predicate: str, *, is_test: bool) -> set[bool]:
    """Evaluate a predicate for every choice of what a build may or may not have."""
    python = predicate.replace("not(", "no(").replace('feature = "slow"', "slow")
    calls = {
        "all": lambda *parts: all(parts),
        "any": lambda *parts: any(parts),
        "no": lambda part: not part,
    }
    return {
        eval(python, {"__builtins__": {}}, {**calls, "test": is_test, "unix": unix, "slow": slow})
        for unix in (False, True)
        for slow in (False, True)
    }


@given(_PREDICATE)
def test_a_condition_is_certain_only_if_it_holds_in_every_build(predicate: str) -> None:
    """Where nothing but ``test`` occurs, it is certain exactly when it holds."""
    (item,) = gate.rust_definitions(f"#[cfg({predicate})]\nfn f() {{}}")
    for is_test, certain in ((True, item.is_tested), (False, item.is_shipped)):
        always = _values(predicate, is_test=is_test) == {True}
        assert always or not certain
        if "unix" not in predicate and "slow" not in predicate:
            assert certain == always
