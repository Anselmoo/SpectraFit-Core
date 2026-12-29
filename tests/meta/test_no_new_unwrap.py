"""Tests for scripts/check_no_new_unwrap.py, the gate against new panicking calls.

Each rule of the script has a small Rust snippet here. Beside that, the real
crates must pass, and a call planted into a copy of a real file must be found.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check_no_new_unwrap.py"
sys.path.insert(0, str(ROOT / "scripts"))

import check_no_new_unwrap as gate

CALL = "fn f() { x.unwrap(); }\n"


def _lines(source: str) -> list[int]:
    """Lines of the findings in one snippet."""
    return [finding.line for finding in gate.scan_source(source).findings]


def _found_in(repo: Path, files: dict[str, str]) -> list[str]:
    """Write ``files`` into the crate ``a`` of ``repo`` and return those with findings."""
    crate = repo / "crates" / "a"
    for name, text in files.items():
        path = crate / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    _, findings = gate.scan_repository(repo)
    return sorted(path.relative_to("crates/a").as_posix() for path in findings)


@pytest.mark.parametrize(
    "source",
    [
        "x.unwrap()",
        'x.expect("set")',
        "x.unwrap_err()",
        'x.expect_err("refused")',
        "x . unwrap ( )",
        "pair.0.unwrap()",
        "x.r#unwrap()",
        "x.map(Option::unwrap)",
        "Result::unwrap(x)",
        "Option::<u8>::unwrap(x)",
        "macro_rules! m { ($x:expr) => { $x.unwrap() }; }",
    ],
)
def test_panicking_call_counts(source: str) -> None:
    assert _lines(source) == [1]


@pytest.mark.parametrize(
    "source",
    [
        "",
        "x",
        "x.unwrap_or(0)",
        "x.unwrap_or_else(|| 0)",
        "x.unwrap_or_default()",
        "x.unwrap",
        "unwrap(x)",
        "parser::expect(x)",
        "#[expect(dead_code)] fn f() {}",
        "fn unwrap(self) {}",
    ],
)
def test_other_code_does_not_count(source: str) -> None:
    assert _lines(source) == []


def test_call_split_over_lines_counts_at_the_method_name() -> None:
    assert _lines('let a = x\n    .get(0)\n    .expect(\n        "set",\n    );\n') == [3]
    assert _lines("let a = x\n    .\n    unwrap\n    ();\n") == [3]


@pytest.mark.parametrize(
    "hidden",
    [
        "// x.unwrap()",
        "/// x.unwrap()",
        "//! x.unwrap()",
        "/* x.unwrap() */",
        "/* a /* b */ x.unwrap() */",
        "/** x.unwrap() */",
        '"x.unwrap()"',
        r'"\" x.unwrap()"',
        r'"\\"',
        '"a\nx.unwrap()"',
        'r"\\"',
        'r#"" x.unwrap()"#',
        'r##""# x.unwrap()"##',
        'br#"" x.unwrap()"#',
        'b"x.unwrap()"',
        'c"x.unwrap()"',
        '"// "',
        '"/* "',
        "'\"'",
        "b'\"'",
        r"'\''",
        r"'\\'",
        r"'\u{22}'",
        "'{'",
        "&'a str",
        "'a: loop {}",
        "['a', 'b']",
    ],
)
def test_text_is_hidden_and_the_code_after_it_is_not(hidden: str) -> None:
    """The text counts for nothing, and the scan finds its way back to the code."""
    source = f"{hidden}\n;y.unwrap();"
    assert _lines(source) == [source.count("\n") + 1]


@pytest.mark.parametrize(
    ("attribute", "is_test"),
    [
        ("#[cfg(test)]", True),
        ("#[test]", True),
        ("#[cfg( test, )]", True),
        ("#[allow(dead_code)] #[cfg(test)]", True),
        ("#[cfg(test)] /// Text.\n #[allow(dead_code)]", True),
        ("#[cfg(all(test, unix))]", True),
        ("#[cfg(all(unix, test))]", True),
        ("#[cfg(any(test, all(unix, test)))]", True),
        ('#[cfg(any(test, feature = "testing"))]', False),
        ('#[cfg(any(feature = "testing", test))]', False),
        ("#[cfg(any())]", False),
        ("#[cfg(all(unix, windows))]", False),
        ("#[cfg(not(test))]", False),
        ("#[cfg(all(unix, not(test)))]", False),
        ('#[cfg(feature = "test")]', False),
        ("#[cfg_attr(test, allow(dead_code))]", False),
        ("#[inline]", False),
    ],
)
def test_only_a_cfg_that_requires_test_hides_code(attribute: str, is_test: bool) -> None:
    """``all`` needs one test part, ``any`` needs only test parts, ``not`` never counts."""
    assert bool(_lines(f"{attribute} {CALL}")) is not is_test


@pytest.mark.parametrize(
    "item",
    [
        "mod tests { fn f() { x.unwrap(); } }",
        "pub(crate) mod tests { mod inner { fn f() { x.unwrap(); } } }",
        "fn f() { x.unwrap(); }",
        "pub(crate) const unsafe fn f<A, B>(a: A) -> B where A: C<D>, B: E { x.unwrap(); }",
        'unsafe extern "C" fn f() { x.unwrap(); }',
        "fn f(a: A<{ 1 + 1 }>) -> impl Fn() -> u8 { x.unwrap(); }",
        "fn f();",
        "impl<A, B> C<A> for D<{ N }> { fn f() { x.unwrap(); } }",
        "unsafe impl A for B {}",
        "trait A { fn f() { x.unwrap(); } }",
        "struct A { a: B<C, D> }",
        "struct A(B<C, D>);",
        "union A { a: u8 }",
        'extern "C" { fn f(); }',
        "extern crate a;",
        "use a::{b, c};",
        "type A = B<C, D>;",
        "static A: B = const { x.unwrap() };",
        "const A: B = { x.unwrap() }.unwrap();",
        "thread_local! { static A: B = x.unwrap(); }",
        "macro_rules! a { () => { x.unwrap() }; }",
        "macro_rules! a ( () => { x.unwrap() }; );",
    ],
)
def test_test_item_is_hidden_up_to_its_end(item: str) -> None:
    """The item is hidden and the next one is not."""
    assert _lines(f"#[cfg(test)]\n{item}\n{CALL}") == [3]


@pytest.mark.parametrize(
    "statement",
    [
        "let a = x.unwrap();",
        "let Some(a) = x.unwrap() else { y.unwrap(); };",
        "CALLS.with(|c| { c.unwrap(); });",
        "a::<B, C>().unwrap();",
        "a! { x.unwrap() }",
        "a! { b }.unwrap();",
        "{ x.unwrap(); }",
        "unsafe { x.unwrap(); }",
        "const { x.unwrap() }",
        "if a { x.unwrap(); } else if b { x.unwrap(); } else { x.unwrap(); }",
        "if let A { a } = b { x.unwrap(); }",
        "for A { a } in b { x.unwrap(); }",
        "while a < b { x.unwrap(); }",
        "'a: loop { x.unwrap(); }",
        "match a { B => x.unwrap(), }",
        "match a { B => x }.unwrap();",
    ],
)
def test_test_statement_is_hidden_up_to_its_end(statement: str) -> None:
    """The statement is hidden and the next one is not."""
    assert _lines(f"fn f() {{\n#[cfg(test)]\n{statement}\ny.unwrap();\n}}") == [4]


@pytest.mark.parametrize(
    ("before", "element", "after"),
    [
        ("struct A {", "a: B<C, D>,", "b: [u8; x.unwrap()] }"),
        ("struct A {", "pub(crate) a: u8,", "b: [u8; x.unwrap()] }"),
        ("struct A {", "a: u8", "} fn f() { x.unwrap(); }"),
        ("fn f() { A {", "a: x.unwrap(),", "b: x.unwrap() } }"),
        ("fn f() { A {", "a: b < c,", "d: x.unwrap() > e } }"),
        ("fn f() { A {", "union: a,", "b: x.unwrap() } }"),
        ("enum A {", "B { a: u8 },", "C = x.unwrap() }"),
        ("fn f() { match a {", "B if c < d => x.unwrap(),", "_ => x.unwrap() } }"),
        ("fn f() { match a {", "B { c } => { x.unwrap(); }", "_ => x.unwrap() } }"),
        ("fn f() { match a {", "B => if c { x.unwrap() } else { d }", "_ => x.unwrap() } }"),
        ("fn f() { match a {", "B => 'a: loop { x.unwrap(); }", "_ => x.unwrap() } }"),
        ("fn f() { match a {", "B => { x.unwrap(); }", "..=5 => x.unwrap() } }"),
        ("fn f() { match a {", "B => b! { x.unwrap() }", "..=5 => x.unwrap() } }"),
        ("fn f() {", "x.unwrap()", "} fn g() { x.unwrap(); }"),
    ],
)
def test_test_element_is_hidden_up_to_its_end(before: str, element: str, after: str) -> None:
    """A field, a variant, an arm or a last expression is hidden, what follows is not."""
    assert _lines(f"{before}\n#[cfg(test)]\n{element}\n{after}") == [4]


def test_macro_variable_after_a_test_attribute_hides_nothing() -> None:
    source = "macro_rules! m { ($i:item) => {\n#[cfg(test)] $i\nfn f() { x.unwrap(); } }; }"
    assert _lines(source) == [3]


def test_inner_attribute_hides_the_block_around_it() -> None:
    assert _lines(f"#![cfg(test)]\n{CALL}") == []
    assert _lines(f"#![allow(dead_code)]\n{CALL}") == [2]
    assert _lines(f"mod a {{\n#![cfg(test)]\n{CALL}}}\n{CALL}") == [5]


@pytest.mark.parametrize(
    "receiver",
    ["self", "mut self", "&self", "&mut self", "&'a mut self", "self: Box<Self>"],
)
def test_own_method_is_accepted_on_self_only(receiver: str) -> None:
    source = (
        f"impl P {{ fn expect<'a>({receiver}, want: T) -> R {{}}\n"
        "fn a(&mut self) { self.expect(T)?; }\n"
        "fn b(&mut self) { self.next.expect(T); }\n"
        "fn c(&mut self) { other.expect(T); }\n"
        "fn d(&mut self) { self.unwrap(); } }\n"
    )
    assert _lines(source) == [3, 4, 5]


@pytest.mark.parametrize(
    "definition",
    ["", "fn expect(want: T) {}", "fn expect() {}", "#[cfg(test)] fn expect(&self) {}"],
)
def test_self_counts_without_an_own_method(definition: str) -> None:
    assert _lines(f"{definition}\nfn a(&self) {{ self.expect(T); }}") == [2]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("x.unwrap(); // unwrap-ok: checked above", []),
        ("// unwrap-ok: checked above\nx.unwrap();", []),
        ("    //unwrap-ok:checked above\n    x.unwrap();", []),
        ("x\n    // unwrap-ok: checked above\n    .unwrap();", []),
        ("// unwrap-ok: checked above\nx.unwrap(); // unwrap-ok:", []),
        ("x.unwrap(); // unwrap-ok:", [1]),
        ("x.unwrap(); // unwrap-ok: -", [1]),
        ("x.unwrap(); // unwrap-ok", [1]),
        ("x.unwrap(); // unwrap-okay: checked above", [1]),
        ("// unwrap-ok:\nx.unwrap();", [2]),
        ("// unwrap-ok: checked above\n\nx.unwrap();", [3]),
        ("// unwrap-ok: checked above\nx.unwrap();\ny.unwrap();", [3]),
        ("x.unwrap(); // unwrap-ok: checked above\ny.unwrap();", [2]),
        ("x.unwrap();\n// unwrap-ok: checked above", [1]),
        ("/// unwrap-ok: checked above\nx.unwrap();", [2]),
        ('let a = "// unwrap-ok: checked above"; x.unwrap();', [1]),
    ],
)
def test_exception_needs_a_reason_on_the_line_or_the_line_above(
    source: str,
    expected: list[int],
) -> None:
    assert _lines(source) == expected


def test_empty_reason_has_its_own_advice() -> None:
    advice = [
        gate.scan_source(f"x.unwrap(); {end}").findings[0].advice for end in ("", "// unwrap-ok:")
    ]
    assert advice == [gate.ADVICE, gate.ADVICE_EMPTY]


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        ({"src/lib.rs": CALL}, ["src/lib.rs"]),
        ({"src/lib.rs": "mod b;", "src/b.rs": CALL}, ["src/b.rs"]),
        ({"src/lib.rs": "#[cfg(test)] mod tests;", "src/tests.rs": CALL}, []),
        ({"src/lib.rs": "#[cfg(test)] mod tests;", "src/tests/mod.rs": CALL}, []),
        ({"src/lib.rs": "#[cfg(test)] pub(crate) mod r#try;", "src/try.rs": CALL}, []),
        (
            {"src/lib.rs": "mod b;", "src/b.rs": "#[cfg(test)] mod tests;", "src/b/tests.rs": CALL},
            [],
        ),
        (
            {
                "src/lib.rs": "mod b;",
                "src/b.rs": '#[cfg(test)]\n#[path = "b_tests.rs"]\nmod tests;',
                "src/b_tests.rs": CALL,
            },
            [],
        ),
        (
            {"src/lib.rs": '#[path = "t.rs"] #[cfg(test)] mod tests;', "src/t.rs": CALL},
            [],
        ),
        (
            {
                "src/lib.rs": "#[cfg(test)] mod tests;",
                "src/tests.rs": "mod c;",
                "src/tests/c.rs": CALL,
            },
            [],
        ),
        (
            {
                "src/lib.rs": '#[cfg(test)] #[path = "t.rs"] mod tests;',
                "src/t.rs": "mod c;",
                "src/c.rs": CALL,
            },
            [],
        ),
        ({"src/lib.rs": '#[cfg(test)] #[path = "rng.rs"] mod t;', "src/rng.rs": CALL}, []),
        ({"src/lib.rs": '#[cfg(test)] #[path = r#"rr.rs"#] mod t;', "src/rr.rs": CALL}, []),
        ({"src/lib.rs": "#[cfg(test)] mod t { mod c; }", "src/t/c.rs": CALL}, []),
        ({"src/lib.rs": "mod a { fn f() {} } #[cfg(test)] mod t;", "src/t.rs": CALL}, []),
        (
            {
                "src/lib.rs": '#[cfg(test)] mod b; mod c { #[path = "../b.rs"] mod b; }',
                "src/b.rs": CALL,
            },
            ["src/b.rs"],
        ),
        (
            {"src/lib.rs": '#[cfg(any(test, feature = "t"))] pub mod b;', "src/b.rs": CALL},
            ["src/b.rs"],
        ),
        ({"src/lib.rs": "// #[cfg(test)] mod b;", "src/b.rs": CALL}, ["src/b.rs"]),
        (
            {"src/lib.rs": "", "src/b.rs": "#[cfg(test)] mod b2;\nmod c;", "src/c.rs": CALL},
            ["src/c.rs"],
        ),
        ({"src/lib.rs": "", "src/bin/b.rs": CALL}, ["src/bin/b.rs"]),
        ({"src/lib.rs": "", "src/tests/b.rs": CALL}, ["src/tests/b.rs"]),
        (
            {"src/lib.rs": "", "tests/b.rs": CALL, "benches/b.rs": CALL, "examples/b.rs": CALL},
            [],
        ),
    ],
)
def test_file_is_skipped_only_when_tests_alone_load_it(
    tmp_path: Path,
    files: dict[str, str],
    expected: list[str],
) -> None:
    assert _found_in(tmp_path, files) == expected


HIDDEN_PIECES = [
    "// x.unwrap()\n",
    "/* /* */ x.unwrap() */",
    'const A: &str = r#"" x.unwrap() {"#;',
    "const B: char = '\"';",
    "#[cfg(test)] mod t { fn f() { x.unwrap(); } }",
    "#[cfg(test)] const C: A<B, D> = x.unwrap();",
    "#[cfg(test)] fn g<'a, T>(a: &'a T) { if a < b { x.unwrap(); } }",
    "fn h() { #[cfg(test)] if a { x.unwrap(); } else { y.unwrap(); } }",
    "struct S { #[cfg(test)] a: A<B, C>, b: u8 }",
]


@given(st.lists(st.sampled_from([*HIDDEN_PIECES, CALL])))
def test_order_of_the_pieces_does_not_matter(pieces: list[str]) -> None:
    """In any sequence of items, exactly the normal calls are found."""
    expected = [2 * n + 1 for n, piece in enumerate(pieces) if piece == CALL]
    assert _lines("\n\n".join(piece.rstrip("\n") for piece in pieces)) == expected


@given(st.text(alphabet="#[](){}<>!/*'\"\\;,:.=r \ncfgtestmodunwrap", max_size=60))
def test_broken_source_never_stops_the_scan(source: str) -> None:
    for finding in gate.scan_source(source).findings:
        assert "unwrap" in finding.text


def test_the_crates_have_no_panicking_call(capsys: pytest.CaptureFixture[str]) -> None:
    if not (ROOT / "crates").is_dir():
        pytest.skip("crates/ is not part of this checkout")
    code = gate.main(ROOT)
    captured = capsys.readouterr()
    assert code == 0, captured.err


def test_planted_call_in_a_copy_of_a_real_file_is_found(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The file has an own ``expect`` method and a test module, and neither hides the call."""
    name = "crates/spectrafit-graph/src/expr.rs"
    if not (ROOT / name).is_file():
        pytest.skip("crates/ is not part of this checkout")
    copy = tmp_path / name
    copy.parent.mkdir(parents=True)
    shutil.copy(ROOT / name, copy)
    assert gate.main(tmp_path) == 0

    anchor = "        self.expect(&Token::RParen)?;\n"
    planted = "        self.next().unwrap();\n"
    text = copy.read_text(encoding="utf-8")
    assert text.count(anchor) == 1
    copy.write_text(text.replace(anchor, planted + anchor), encoding="utf-8")
    line = text[: text.index(anchor)].count("\n") + 1

    capsys.readouterr()
    assert gate.main(tmp_path) == 1
    assert capsys.readouterr().err == (
        f"no-new-unwrap: FAILED\n\n{name}:{line}\n    {planted.strip()}\n    {gate.ADVICE}\n\n"
    )


def test_checkout_without_rust_files_fails(tmp_path: Path) -> None:
    """A wrong path must not pass as a clean result."""
    assert gate.main(tmp_path) == 1


def test_script_runs_without_the_project_environment() -> None:
    """The hook starts the file directly, so it must be executable and need no package."""
    if not (ROOT / "crates").is_dir():
        pytest.skip("crates/ is not part of this checkout")
    assert SCRIPT.stat().st_mode & 0o111
    proc = subprocess.run(
        [sys.executable, "-S", str(SCRIPT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.startswith("no-new-unwrap: OK")
