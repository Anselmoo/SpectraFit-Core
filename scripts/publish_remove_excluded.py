#!/usr/bin/env python3
"""Remove non-published paths from the working tree before snapshotting.

Extracted from the inline ``python3 -c "..."`` block that used to live in
``publish:github``'s script (.gitlab/70-publish.yml). Runs BEFORE rrt's
``git publish-snapshot`` ever creates its internal ``git checkout --orphan``
branch — on that orphan branch there is no HEAD commit yet, so git's "does
this match HEAD" safety check trivially fails for every file and rrt's own
``git rm -r --ignore-unmatch`` (used by its ``--exclude`` flag) refuses due to
a missing ``-f``/--force (a repo-release-tools 1.11.2 bug). Removing the
non-published paths here, on the real ``main`` checkout,
sidesteps the bug entirely.

Used by the manual ``publish:github:reset`` job via
``scripts/publish_snapshot.sh``.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from publish_exclusions import git_paths, is_excluded


def excluded_tracked_paths() -> list[str]:
    """Return every path of the index outside the public publish scope."""
    return [path for path in git_paths("ls-files", "-z") if is_excluded(path)]


def remove_paths(paths: list[str]) -> None:
    """Remove ``paths`` from the index and the working tree.

    ``--literal-pathspecs``: a private file called ``*.md`` names itself and
    not every published Markdown file.
    """
    subprocess.run(
        ["git", "--literal-pathspecs", "rm", "-r", "-f", "--ignore-unmatch", "--", *paths],
        check=True,
    )


def main() -> int:
    """Remove every tracked path outside the public publish scope.

    The index is read again afterwards, because ``git rm --ignore-unmatch``
    says nothing about a name it does not find.

    Returns:
        int: 0 when no such path is left, 1 when one is.
    """
    to_remove = excluded_tracked_paths()
    if not to_remove:
        print("Every tracked path is published — nothing to remove.")
        return 0
    remove_paths(to_remove)
    left = excluded_tracked_paths()
    if left:
        print(f"REFUSED: non-published path(s) still tracked: {left}", file=sys.stderr)
        return 1
    print(f"Removed {len(to_remove)} non-published path(s) before snapshotting.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
