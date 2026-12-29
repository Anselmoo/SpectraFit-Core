"""``build_node_free_cols`` cannot fail on any node id or parameter name.

It once split each free key ``"{node}.{param}"`` at the first dot and
unwrapped the lookups, so a node id ``a.b`` panicked. The function now works
from indices; this test pins that it has no ``unwrap``/``expect`` and no
unchecked ``x[i]`` indexing (``get``/``get_mut`` only).
"""

from __future__ import annotations

import re
from pathlib import Path

COMPILER = Path(__file__).resolve().parents[2] / "crates/spectrafit-graph/src/compiler.rs"


def _function_body(source: str, name: str) -> str:
    start = source.index(f"fn {name}(")
    open_brace = source.index("{", source.index(")", start))
    depth = 0
    for i in range(open_brace, len(source)):
        depth += {"{": 1, "}": -1}.get(source[i], 0)
        if depth == 0:
            return source[open_brace : i + 1]
    msg = f"unbalanced braces in {name}"
    raise AssertionError(msg)


def test_build_node_free_cols_has_no_unwrap_and_no_unchecked_indexing() -> None:
    body = _function_body(COMPILER.read_text(encoding="utf-8"), "build_node_free_cols")
    assert ".unwrap()" not in body
    assert ".expect(" not in body
    # `name[` or `)[` is an index expression; `vec![` and slice types `&[` are not.
    assert not re.search(r"[\w)\]]\[", body), body


def test_body_extraction_sees_an_index_expression() -> None:
    body = _function_body("fn f(x: &[u8]) -> u8 {\n    let v = vec![1];\n    x[0] + v[0]\n}\n", "f")
    assert re.search(r"[\w)\]]\[", body)
    assert ".unwrap()" not in body
