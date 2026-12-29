"""Every ``_core`` entry point decodes its graph, data and options JSON
through ``decode_graph``, ``decode_data`` and ``decode_options``.

Those helpers also check ``schema_version``; a raw ``serde_json::from_str``
into one of the input types elsewhere in the binding would skip that check.
"""

from __future__ import annotations

import re
from pathlib import Path

LIB = Path(__file__).resolve().parents[2] / "crates/spectrafit-core/src/lib.rs"
INPUT_TYPES = ("FitGraphSpec", "FitOptionsSpec", "MeasurementInput", "MeasurementSpec")
HELPERS = ("decode_graph", "decode_options", "decode_data")


def _raw_decodes(source: str) -> list[str]:
    """Lines that deserialise JSON straight into an input type."""
    types = "|".join(INPUT_TYPES)
    pattern = re.compile(
        rf":\s*(?:Vec<)?(?:{types})>?\s*=\s*serde_json::from_(?:str|value|slice)"
        rf"|serde_json::from_(?:str|value|slice)::<(?:Vec<)?(?:{types})",
    )
    return [line.strip() for line in source.splitlines() if pattern.search(line)]


def _helper_bodies(source: str) -> str:
    bodies = []
    for name in HELPERS:
        start = source.index(f"fn {name}(")
        bodies.append(source[start : source.index("\n}\n", start)])
    return "\n".join(bodies)


def test_input_json_is_decoded_only_inside_the_helpers() -> None:
    source = LIB.read_text(encoding="utf-8")
    inside = _raw_decodes(_helper_bodies(source))
    assert len(inside) == 3, inside
    everywhere = _raw_decodes(source)
    assert sorted(everywhere) == sorted(inside), [line for line in everywhere if line not in inside]


def test_raw_decode_pattern_sees_both_spellings() -> None:
    sample = (
        "let g: FitGraphSpec = serde_json::from_str(s)?;\n"
        "let o = serde_json::from_str::<FitOptionsSpec>(s)?;\n"
        "let p: HashMap<String, f64> = serde_json::from_str(s)?;\n"
    )
    assert len(_raw_decodes(sample)) == 2
