"""The Rust crates never build Rayon's global thread pool.

The engine runs its parallel work in its own lazily built, named pools
(``crates/spectrafit-core/src/pool.rs``). A ``build_global`` call anywhere in
``crates/`` would bring back the old behaviour, where importing the extension
started one thread per core in every process that imported it.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CRATES = ROOT / "crates"


def _hits_by_git(needle: str) -> list[str] | None:
    """Lines of tracked files under ``crates/`` that contain ``needle``.

    Returns:
        The ``git grep -n`` output lines, or ``None`` when git or the work tree
        is unavailable.
    """
    git = shutil.which("git")
    if git is None:
        return None
    proc = subprocess.run(
        [git, "grep", "-n", needle, "--", "crates"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    match proc.returncode:
        case 0:
            return proc.stdout.splitlines()
        case 1:
            return []
        case _:
            return None


def _hits_by_scan(needle: str) -> list[str]:
    """Lines of every file under ``crates/`` that contain ``needle``."""
    hits: list[str] = []
    for path in sorted(CRATES.rglob("*")):
        if not path.is_file() or "target" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        hits.extend(
            f"{path.relative_to(ROOT)}:{n}:{line}"
            for n, line in enumerate(text.splitlines(), start=1)
            if needle in line
        )
    return hits


def test_no_crate_builds_the_global_rayon_pool() -> None:
    """``git grep -n build_global -- crates`` finds nothing."""
    if not CRATES.is_dir():
        pytest.skip("crates/ is not part of this checkout")
    hits = _hits_by_git("build_global")
    if hits is None:
        hits = _hits_by_scan("build_global")
    assert hits == [], "Rayon's global pool is built in:\n" + "\n".join(hits)
