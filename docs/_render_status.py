"""Render the status badge of the home page and the banner of every page from the version.

Run before ``zensical build`` (``poe docs_build`` does):

    uv run --group docs python docs/_render_status.py

The version comes from ``pyproject.toml`` and the last stable one from the newest section of
``CHANGELOG.md`` without a suffix, so neither text has to be changed by hand for a release. A
pre-release names both versions, because ``pip install spectrafit-core`` gives the stable one.
Both files go to ``overrides/_generated/``, where the templates include them, and are ignored by git.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "overrides" / "_generated"
STAGES = {"a": "alpha", "b": "beta", "rc": "release candidate"}


def stable_version(changelog: str) -> str:
    """Return the newest released version without a pre-release suffix."""
    found = re.search(r"^## \[(\d+\.\d+\.\d+)\]", changelog, re.MULTILINE)
    if not found:
        msg = "CHANGELOG.md has no section of a stable version"
        raise SystemExit(msg)
    return found[1]


def index_spelling(version: str) -> str:
    """Return the version as ``pip`` writes it: ``0.2.0-alpha.1`` becomes ``0.2.0a1``."""
    for short, name in (("a", "alpha"), ("b", "beta"), ("rc", "rc")):
        version = re.sub(rf"-{name}\.(\d+)$", rf"{short}\1", version)
    return version


def render(version: str, stable: str) -> tuple[str, str]:
    """Return the badge and the banner as HTML."""
    version = index_spelling(version)
    stage = re.fullmatch(r"\d+\.\d+\.\d+(a|b|rc)\d+", version)
    if stage:
        name = STAGES[stage[1]]
        article = "an" if name[0] in "aeiou" else "a"
        badge = (
            f'<span class="sf-hero__status">Status: {name} ({version})</span>\n'
            f'<span class="sf-hero__status">Stable: {stable}</span>\n'
        )
        banner = (
            f"You are reading the documentation of {version}, {article} {name} for testing. "
            f"Interfaces may still change. The stable version is {stable}: "
            "<code>pip install spectrafit-core</code> gives you that one. "
            f"To try the {name}: <code>pip install spectrafit-core=={version}</code>.\n"
        )
        return badge, banner
    status = "stable" if int(version.split(".", maxsplit=1)[0]) else "beta"
    badge = f'<span class="sf-hero__status">Status: {status} ({version})</span>\n'
    change = "" if status == "stable" else "Interfaces may still change before version 1.0. "
    banner = (
        f"Status: {status} ({version}). {change}"
        "See <a href=\"{{ 'limitations/' | url }}\">Limitations</a> for known gaps.\n"
    )
    return badge, banner


def main() -> int:
    """Write both fragments."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    stable = stable_version((ROOT / "CHANGELOG.md").read_text(encoding="utf-8"))
    badge, banner = render(project["version"], stable)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "status-badge.html").write_text(badge, encoding="utf-8")
    (OUT / "status-banner.html").write_text(banner, encoding="utf-8")
    print(f"[status] {project['version']}, stable {stable}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
