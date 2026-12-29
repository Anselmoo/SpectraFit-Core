"""The crate diagram in the documentation shows the dependencies that the manifests declare."""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).parents[2]
PAGE = ROOT / "docs" / "reference" / "rust" / "overview.md"
PREFIX = "spectrafit-"


def _declared() -> set[tuple[str, str, bool]]:
    """Edges of the workspace: crate, dependency, and whether the dependency is optional."""
    edges = set()
    for manifest in sorted((ROOT / "crates").glob("*/Cargo.toml")):
        crate = manifest.parent.name
        for name, spec in tomllib.loads(manifest.read_text())["dependencies"].items():
            if name.startswith(PREFIX):
                optional = isinstance(spec, dict) and spec.get("optional", False)
                edges.add((crate, name, optional))
    return edges


def _drawn() -> set[tuple[str, str, bool]]:
    """Edges of the diagram; a dashed arrow stands for an optional dependency."""
    diagram = PAGE.read_text().split("```mermaid", 1)[1].split("```", 1)[0]
    names = dict(re.findall(r'^\s*(\w+)\["(spectrafit-[a-z-]+)', diagram, re.MULTILINE))
    arrows = re.findall(r'^\s*(\w+) (-->|-\. "[^"]*" \.->) (\w+)$', diagram, re.MULTILINE)
    return {(names[a], names[b], arrow != "-->") for a, arrow, b in arrows}


def test_crate_diagram_shows_the_declared_dependencies() -> None:
    """No edge is missing, none is invented, and optional ones are dashed."""
    assert _drawn() == _declared()
