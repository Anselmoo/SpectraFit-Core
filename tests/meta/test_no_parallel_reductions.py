"""No unannotated parallel float reduction in the Rust crates.

A Rayon reduction (``sum``, ``reduce``, ``fold``, ``min``, ``max`` or a
``collect::<f64>``) splits its input by the pool's work stealing, so its
floating-point result can depend on the thread count. Every chain that starts at
``par_iter`` / ``par_iter_mut`` / ``into_par_iter`` / ``par_chunks`` /
``par_chunks_exact`` and calls one of those methods on the parallel iterator
itself needs a ``// DETERMINISM:`` note on the line before it that says why the
result is still thread-count invariant. Element-wise ``map`` + ``collect`` into
a ``Vec`` is order-preserving and needs none; a ``min``/``max`` inside a closure
is not a call on the iterator and is not counted.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CRATES = ROOT / "crates"

PAR_START = re.compile(r"\.(par_iter_mut|par_iter|into_par_iter|par_chunks_exact|par_chunks)\s*\(")
METHOD = re.compile(r"\.\s*([A-Za-z_][A-Za-z0-9_]*)\s*(::\s*<[^>]*>)?\s*\(")
REDUCTIONS = frozenset({"sum", "reduce", "fold", "min", "max", "min_by", "max_by", "product"})
NOTE = "// DETERMINISM:"


def _chain_methods(text: str, start: int) -> list[tuple[str, str]]:
    """Methods called on the iterator chain that begins at ``start``.

    Walks forward at bracket depth 0 (closure bodies and arguments are deeper)
    until the chain ends at a ``;`` or ``,`` at depth 0 or an unbalanced closing
    bracket. Returns ``(name, turbofish)`` pairs in call order.
    """
    depth = 0
    i = start
    out: list[tuple[str, str]] = []
    while i < len(text):
        ch = text[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth < 0:
                break
        elif ch in ";," and depth == 0:
            break
        elif ch == "." and depth == 0:
            m = METHOD.match(text, i)
            if m:
                out.append((m.group(1), m.group(2) or ""))
                # Continue at the opening parenthesis, which raises the depth.
                i = m.end() - 1
                continue
        i += 1
    return out


def unannotated_reductions(text: str) -> list[int]:
    """1-based line numbers of parallel reductions without a note above them."""
    lines = text.splitlines()
    hits: list[int] = []
    for m in PAR_START.finditer(text):
        methods = _chain_methods(text, m.start())
        reduces = any(
            name in REDUCTIONS or (name == "collect" and re.fullmatch(r"::\s*<\s*f64\s*>", fish))
            for name, fish in methods
        )
        if not reduces:
            continue
        line_no = text.count("\n", 0, m.start()) + 1
        # The note sits on the line before the statement that holds the call.
        above = [ln.strip() for ln in lines[max(0, line_no - 4) : line_no - 1]]
        if not any(a.startswith(NOTE) for a in above):
            hits.append(line_no)
    return hits


def test_scanner_flags_a_seeded_bad_line(tmp_path: Path) -> None:
    bad = tmp_path / "bad.rs"
    bad.write_text(
        "fn total(v: &[f64]) -> f64 {\n    v.par_iter().map(|x| x * x).sum()\n}\n",
        encoding="utf-8",
    )
    assert unannotated_reductions(bad.read_text(encoding="utf-8")) == [2]
    turbofish = "let s = v\n    .into_par_iter()\n    .map(f)\n    .collect::<f64>();\n"
    assert unannotated_reductions(turbofish) == [2]
    annotated = (
        "fn total(v: &[f64]) -> f64 {\n"
        "    // DETERMINISM: fixed chunking, see below.\n"
        "    v.par_iter().map(|x| x * x).sum()\n}\n"
    )
    assert unannotated_reductions(annotated) == []


def test_scanner_ignores_element_wise_maps_and_inner_min_max() -> None:
    ok = (
        "let v: Vec<f64> = x.par_chunks_exact(2).map(|c| c[0].max(c[1]).min(1.0)).collect();\n"
        "let w: Vec<f64> = x.par_iter().map(|v| v.abs()).collect::<Vec<f64>>();\n"
    )
    assert unannotated_reductions(ok) == []


def test_no_unannotated_parallel_reduction_in_the_crates() -> None:
    offenders = []
    files = sorted(CRATES.rglob("*.rs"))
    assert files, "no Rust sources found"
    for path in files:
        if "target" in path.parts:
            continue
        for line in unannotated_reductions(path.read_text(encoding="utf-8")):
            offenders.append(f"{path.relative_to(ROOT)}:{line}")
    assert offenders == [], "parallel reductions without a // DETERMINISM: note:\n" + "\n".join(
        offenders,
    )
