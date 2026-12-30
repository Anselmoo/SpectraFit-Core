#!/usr/bin/env python3
"""Single source of truth for what reaches the public GitHub mirror.

The publish scope is an **include list**: a tracked path is published only if
it matches one of :data:`PUBLISH_INCLUDE`, and even then not if it matches one
of :data:`EXCLUDE_PATTERNS`. Anything else stays on the primary (GitLab)
remote. A new top-level directory is therefore private until someone adds it
here on purpose; it cannot reach the mirror by being forgotten.

Consulted from four places, which is why it is its own module:

1. ``scripts/publish_sync.py`` — builds the filtered tree for the GitLab ->
   GitHub sync commit.
2. ``scripts/publish_remove_excluded.py`` — removes non-published paths from a
   checkout before the manual orphan-snapshot reset (``publish:github:reset``).
3. ``scripts/fast_lane_gate.py`` — drops non-published paths before asserting
   that a fast-lane change touches only ``.github/**``.
4. ``scripts/guard_public_push.py`` — pre-push hook refusing any push to a
   github.com remote whose tree contains a non-published path, so no branch
   can reach the mirror around the sync.

``pyproject.toml``'s ``[tool.rrt.publish_targets.github]`` table is
informational only; rrt's own ``--exclude`` flag is never invoked, so this
module, not the TOML table, decides what is published.

Every one of them reads its paths from git through :func:`git_paths`, so a name
that git would print quoted is judged by its real spelling.

The include list says what may be published; ``PUBLISH_FILES.txt`` names each file that the
owner has approved. Run as a script with ``--update-list``, this module writes new files below
the marker of that list, where they wait for approval (see ``scripts/publish_approval.py``). Only a new
or removed file changes the list; a new content is searched for private words at the transfer.

``fnmatch``'s ``*`` spans ``/``, so a single ``"<dir>/*"`` pattern covers every
nested path under that directory.
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_export import LIST_FILE, update_list

#: Tracked paths that may be published. Directories use ``"<dir>/*"``; single
#: files are listed by exact name.
PUBLISH_INCLUDE: tuple[str, ...] = (
    # Source, tests, documentation and reproducible evidence.
    "crates/*",
    "python/*",
    "web/*",
    "docs/*",
    "overrides/*",
    "tests/*",
    "reproducibility/*",
    "benchmark/*",
    "scripts/*",
    # CI and development tooling (published for transparency and FAIR reuse).
    ".github/*",
    ".gitlab/*",
    ".gitlab-ci.yml",
    ".claude/*",
    "CLAUDE.md",
    ".mcp.json",
    ".pre-commit-config.yaml",
    # Project metadata and build manifests.
    "README.md",
    "LICENSE",
    "THIRD_PARTY_NOTICES",
    "CHANGELOG.md",
    "CITATION.cff",
    "codemeta.json",
    ".zenodo.json",
    "CONTRIBUTING.md",
    "REVIEW.md",
    "CODE_OF_CONDUCT.md",
    "SECURITY.md",
    "LIMITATIONS.md",
    "ARCHITECTURE.md",
    "CODEOWNERS",
    "Cargo.toml",
    "Cargo.lock",
    "clippy.toml",
    "deny.toml",
    "pyproject.toml",
    "uv.lock",
    "package.json",
    "package-lock.json",
    "tsconfig.json",
    "zensical.toml",
    ".gitignore",
    ".python-version",
)

#: Paths inside an included tree that must still stay private: per-machine
#: tool state and working artifacts that skills write under ``docs/`` by
#: default.
EXCLUDE_PATTERNS: tuple[str, ...] = (
    ".claude/*.local.md",
    ".claude/*.local.json",
    ".claude/scheduled_tasks.lock",
    ".claude/audit/*.jsonl",
    ".claude/docs/*",
    ".claude/workflows/*",
    "docs/superpowers/*",
)


#: Top-level directories that are tracked on the primary remote but are never
#: published (working artifacts, local tool state). Everything outside
#: :data:`PUBLISH_INCLUDE` is private anyway; this list names the known cases so
#: guards can tell "a private repo path" from "an arbitrary string".
PRIVATE_ROOTS: tuple[str, ...] = (
    "analysis",
    ".superpowers",
    "superpowers",
    "vibe-sessions",
    "test-results",
    ".spectrafit_reports",
    ".vscode",
    # The publish hold (scripts/publish_hold.py): it guards the mirror and is
    # never published itself.
    "PUBLISH_HOLD.md",
    # The private words and the list of approved files of scripts/check_export.py.
    "PUBLISH_CHECK.toml",
    "PUBLISH_FILES.txt",
)


def git_paths(*args: str, cwd: Path | None = None) -> list[str]:
    """Run a git command that lists paths with ``-z`` and return the paths.

    Without ``-z`` git prints a name with a non-ASCII character, a quote, a
    backslash or a control character in quotes and escaped. That text names no
    file and matches no pattern, so a filter working on it neither keeps nor
    removes the file it stands for. The output is read as bytes, because text
    mode would turn a carriage return inside a name into a newline and stop at
    a name that is not UTF-8.

    Args:
        *args (str): The git arguments; they have to include ``-z``.
        cwd (Path | None): Where git runs; the current directory if ``None``.

    Returns:
        list[str]: The paths in git's order, decoded with ``os.fsdecode``.

    Raises:
        ValueError: ``-z`` is missing.
        subprocess.CalledProcessError: git failed; its ``stderr`` is text.
    """
    if "-z" not in args:
        msg = f"git_paths needs -z: git {' '.join(args)}"
        raise ValueError(msg)
    done = subprocess.run(["git", *args], cwd=cwd, capture_output=True, check=False)
    if done.returncode != 0:
        error = os.fsdecode(done.stderr)
        raise subprocess.CalledProcessError(done.returncode, done.args, stderr=error)
    return [os.fsdecode(path) for path in done.stdout.split(b"\0") if path]


def _matches(path: str, patterns: Iterable[str]) -> bool:
    return any(fnmatch.fnmatch(path, pattern) for pattern in patterns)


def is_published(path: str) -> bool:
    """Return True if ``path`` is inside the public publish scope."""
    return _matches(path, PUBLISH_INCLUDE) and not _matches(path, EXCLUDE_PATTERNS)


def is_excluded(path: str) -> bool:
    """Return True if ``path`` must not reach the public mirror."""
    return not is_published(path)


def filter_excluded(paths: Iterable[str]) -> list[str]:
    """Return ``paths`` with every non-published entry removed, order preserved."""
    return [path for path in paths if is_published(path)]


def main(argv: list[str] | None = None) -> int:
    """Bring the list of files up to date with the index of git.

    Returns:
        int: 0, also when nothing changed.
    """
    parser = argparse.ArgumentParser(description="Keep the list of published files up to date.")
    parser.add_argument("--update-list", action="store_true", required=True)
    parser.parse_args(argv)
    path = Path(LIST_FILE)
    paths = filter_excluded(git_paths("ls-files", "-z"))
    path.write_text(update_list(path.read_text(encoding="utf-8"), paths), encoding="utf-8")
    print(f"{LIST_FILE}: {len(paths)} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
