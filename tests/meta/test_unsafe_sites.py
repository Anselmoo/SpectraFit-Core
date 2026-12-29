"""Every ``unsafe`` in the Rust crates says directly above why it is sound.

The scan covers all Rust files below ``crates/``, tests included, on every platform, so it also sees
code that only one system compiles. The word counts wherever it is code: in front of a block, a
function, an implementation or an external block. In a comment, a string or an attribute it does not
count.

The reason is a block of ``//`` lines whose first line starts with ``// SAFETY:``. Only attributes
may stand between it and the line with ``unsafe``.

The two allocators of the tests are the exceptions: the signatures of their methods repeat those of the
trait ``GlobalAlloc``, and the comment above the implementation covers them. Their implementations
and their blocks need a comment like all others.

The scan reads tokens and is no compiler. It does not see ``unsafe`` that a macro of another crate
writes.
"""

from __future__ import annotations

import re
import sys
from bisect import bisect_right
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from check_no_new_unwrap import RustFile, Token

#: Files in which ``unsafe fn`` needs no comment of its own.
SIGNATURES_OF_A_TRAIT = frozenset(
    {
        "crates/spectrafit-solver/src/allocation_tests.rs",
        "crates/spectrafit-solver/tests/common/large_allocations.rs",
    },
)
MATH_BACKEND = "crates/spectrafit-models/src/math_backend.rs"
_REASON = re.compile(r"// SAFETY:\s*\S")


def _attribute_tokens(rust: RustFile) -> set[int]:
    """Indices of the tokens that belong to an attribute, outer or inner."""
    found: set[int] = set()
    for index, token in enumerate(rust.tokens):
        if token.text != "#" or index in found:
            continue
        opening = index + 2 if rust.text(index + 1) == "!" else index + 1
        if rust.text(opening) == "[":
            found.update(range(index, rust.closer[opening] + 1))
    return found


def _lines(starts: list[int], tokens: list[Token]) -> set[int]:
    """All lines, from 1, that the tokens touch; ``starts`` holds the offset of each line."""
    return {
        line
        for token in tokens
        for line in range(
            bisect_right(starts, token.pos),
            bisect_right(starts, token.pos + len(token.text) - 1) + 1,
        )
    }


def unsafe_sites(source: str, *, signatures_exempt: bool = False) -> list[tuple[int, bool]]:
    """Return line and verdict of each ``unsafe``: whether a reason stands directly above it."""
    rust = RustFile(source)
    starts = [0, *(end.end() for end in re.finditer("\n", source))]
    attributes = _attribute_tokens(rust)
    code = [index for index in range(len(rust.tokens)) if index not in attributes]
    code_lines = _lines(starts, [rust.tokens[index] for index in code])
    # A line that holds an attribute and code belongs to the code.
    attribute_lines = _lines(starts, [rust.tokens[index] for index in attributes]) - code_lines
    comments = {
        line: comment.text
        for comment in rust.comments
        if not source[starts[(line := bisect_right(starts, comment.pos)) - 1] : comment.pos].strip()
    }
    sites = []
    for index in code:
        if rust.text(index) != "unsafe" or (signatures_exempt and rust.text(index + 1) == "fn"):
            continue
        line = bisect_right(starts, rust.tokens[index].pos)
        above = line - 1
        while above in attribute_lines:
            above -= 1
        while above - 1 in comments and above in comments:
            above -= 1
        sites.append((line, _REASON.match(comments.get(above, "")) is not None))
    return sites


def test_every_unsafe_has_its_reason_directly_above() -> None:
    sites = {
        path.relative_to(ROOT).as_posix(): unsafe_sites(
            path.read_text(encoding="utf-8"),
            signatures_exempt=path.relative_to(ROOT).as_posix() in SIGNATURES_OF_A_TRAIT,
        )
        for path in sorted((ROOT / "crates").rglob("*.rs"))
    }
    # The scan has to reach the known sites, also the one that only macOS compiles.
    assert {name for name, found in sites.items() if found} >= {
        MATH_BACKEND,
        *SIGNATURES_OF_A_TRAIT,
    }
    bare = [f"{name}:{line}" for name, found in sites.items() for line, ok in found if not ok]
    assert bare == [], "`unsafe` without a `// SAFETY:` comment directly above:\n" + "\n".join(bare)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        # A reason directly above, of one line or more.
        ("// SAFETY: checked.\nunsafe { f() }", [(2, True)]),
        (
            "fn g() {\n    // SAFETY: checked\n    // above.\n    let x = unsafe { f() };\n}",
            [(4, True)],
        ),
        # Attributes between, on one line or more, with a comment behind them.
        ("// SAFETY: sound.\n#[allow(unsafe_code)] // why\nunsafe impl A for B {}", [(3, True)]),
        ("// SAFETY: sound.\n#[cfg(all(\n    unix,\n))]\n#[inline]\nunsafe fn f() {}", [(6, True)]),
        # No reason, an empty one, another comment, or the wrong form.
        ("unsafe { f() }", [(1, False)]),
        ("\nunsafe { f() }", [(2, False)]),
        ("// SAFETY:\nunsafe { f() }", [(2, False)]),
        ("// It is fine.\nunsafe { f() }", [(2, False)]),
        ("// Safety: sound.\nunsafe { f() }", [(2, False)]),
        ("/// SAFETY: sound.\nunsafe fn f() {}", [(2, False)]),
        ("/* SAFETY: sound. */\nunsafe { f() }", [(2, False)]),
        # The comment starts with another line.
        ("// It is fine.\n// SAFETY: sound.\nunsafe { f() }", [(3, False)]),
        # Not directly above: an empty line, code, or a comment behind code.
        ("// SAFETY: sound.\n\nunsafe { f() }", [(3, False)]),
        ("// SAFETY: sound.\ng();\nunsafe { f() }", [(3, False)]),
        ("g(); // SAFETY: sound.\nunsafe { f() }", [(2, False)]),
        ("// SAFETY: sound.\n#[inline] fn g() {\nunsafe { f() }}", [(3, False)]),
        ("unsafe { f() } // SAFETY: sound.", [(1, False)]),
        # One reason does not serve the next site.
        ("// SAFETY: sound.\nunsafe { f() }\nunsafe { g() }", [(2, True), (3, False)]),
        # Every form of the keyword counts.
        ('unsafe extern "C" { fn f(); }', [(1, False)]),
        ("unsafe trait A {}\nunsafe impl A for B {}", [(1, False), (2, False)]),
        # Comments, strings, attributes and longer words do not count.
        ("// unsafe\n/* unsafe /* unsafe */ unsafe */\n/// unsafe\nfn f() {}", []),
        ('let a = "unsafe { }"; let b = r#"a " unsafe"#; let c = b"unsafe";', []),
        ("#![deny(unsafe_code)]\n#[unsafe(no_mangle)]\nfn f() {}", []),
        ("let unsafe_count = is_unsafe(r#unsafe);", []),
        # A quote or a comment mark inside a literal hides nothing behind it.
        ("let c = '\"'; unsafe { f() }", [(1, False)]),
        ('let c = "// "; unsafe { f() }', [(1, False)]),
        ("", []),
    ],
)
def test_the_scan_on_small_samples(source: str, expected: list[tuple[int, bool]]) -> None:
    assert unsafe_sites(source) == expected


def test_only_the_signatures_are_exempt_in_an_allocator() -> None:
    source = "unsafe impl A for B {\n    unsafe fn f() {\n        unsafe { g() }\n    }\n}"
    assert unsafe_sites(source, signatures_exempt=True) == [(1, False), (3, False)]
    assert unsafe_sites(source) == [(1, False), (2, False), (3, False)]
