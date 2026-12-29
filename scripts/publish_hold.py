#!/usr/bin/env python3
"""Publish hold: while ``PUBLISH_HOLD.md`` exists, nothing is published to GitHub.

The hold is a committed file at the repository root, so it travels with every
commit on ``main`` and is lifted only by a reviewed merge request that deletes
it. It is outside the publish scope (``scripts/publish_exclusions.py``), so it
never reaches the mirror itself.

Every writer to the GitHub mirror consults it first and refuses loudly (exit 1,
never a silent skip):

* ``scripts/publish_sync.py`` (``publish:github``, ``publish:github:fast``),
* ``scripts/publish_snapshot.sh`` (``publish:github:reset``),
* ``scripts/guard_public_push.py`` (the local pre-push hook): every push to a
  github.com remote is refused while the hold exists,
* the ``publish:github*`` jobs in ``.gitlab/70-publish.yml``, whose first script
  entry runs this module, and whose rules make them manual-only with
  ``allow_failure: false`` while the file exists.

The CI variable ``PUBLISH_GITHUB`` stays the on/off switch for the jobs; the hold
is the second, versioned layer, which a pipeline variable cannot override.

Stdlib-only, like every script the publish jobs run with bare ``python3``.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

#: The hold file's name, at the repository root.
HOLD_FILE = "PUBLISH_HOLD.md"


def repo_root(start: Path | None = None) -> Path:
    """Return the top level of the git work tree containing ``start`` (or cwd)."""
    out = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=start or Path.cwd(),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return Path(out)


def hold_path(root: Path) -> Path | None:
    """Return the hold file under ``root`` if it exists, else None."""
    path = root / HOLD_FILE
    return path if path.is_file() else None


def refusal(root: Path, action: str) -> str | None:
    """Return the refusal message for ``action`` if a hold is active, else None."""
    path = hold_path(root)
    if path is None:
        return None
    reason = path.read_text(encoding="utf-8").strip()
    return "\n".join(
        [
            f"publish_hold: REFUSING {action}: {HOLD_FILE} is present.",
            "  Nothing may be published to the GitHub mirror while the hold exists.",
            "  Lift it only by merging an MR that deletes the file, on the owner's",
            "  decision. The hold file says:",
            "",
            *[f"    {line}" for line in reason.splitlines()],
        ],
    )


def main(argv: list[str]) -> int:
    """Exit 1 with the refusal if a hold is active; 0 otherwise."""
    action = argv[0] if argv else "the publish"
    message = refusal(repo_root(), action)
    if message is None:
        print(f"publish_hold: no {HOLD_FILE}; {action} may proceed.")
        return 0
    print(message, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
