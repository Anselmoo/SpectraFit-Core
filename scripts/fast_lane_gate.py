#!/usr/bin/env python3
"""Fast-lane publish diff-gate for publish:github:fast.

Given the currently-published GitHub `main` SHA (base) and a head ref
(default HEAD), asserts the change is safe to publish without waiting for
the full GitLab CI pipeline: every changed path (after dropping paths outside
the publish scope) must live under `.github/`, and every changed
`.yml`/`.yaml` path among them must parse as valid YAML.

GitLab CI never executes `.github/**` at all, so waiting for the full
pipeline (lint/test/coverage/build/pages) buys zero extra safety for this
class of change — only latency.

One exception, for an urgent repair: paths outside `.github/` pass if the variable
`HOTFIX_COMMIT`, given when the job is started by hand, is the full SHA of the head commit.
It names one commit, so it cannot let a later one through. The gate says when it was used. The
YAML check, the checks of the export and those on GitHub stay.

If the gate fails for any reason, it exits 1 with a message identifying the
offending path(s)/error and pointing at the full-pipeline `publish:github`
job as the fallback.
"""

from __future__ import annotations

import argparse
import io
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from publish_exclusions import filter_excluded, git_paths

_GITHUB_PREFIX = ".github/"
_HOTFIX_VARIABLE = "HOTFIX_COMMIT"
_FALLBACK_MESSAGE = (
    "Use the full-pipeline `publish:github` job instead — it waits for "
    "lint/test/coverage/build/pages before publishing."
)


class GitDiffError(Exception):
    """Raised when git diff fails (e.g., invalid/unreachable base_ref)."""


def _git_diff_names(base_ref: str, head_ref: str) -> list[str]:
    try:
        # As a rename, git would name the new path only and hide the removal of the old one.
        return git_paths("diff", "-z", "--no-renames", "--name-only", base_ref, head_ref)
    except subprocess.CalledProcessError as exc:
        error_msg = exc.stderr or str(exc)
        raise GitDiffError(
            f"Could not diff {base_ref}..{head_ref}: {error_msg}",
        ) from exc


def classify_paths(paths: list[str]) -> tuple[list[str], list[str]]:
    """Drop non-published paths, then split into (kept, offending).

    `kept` is every changed path inside the publish scope.
    `offending` is the subset of `kept` NOT starting with `.github/`.
    """
    kept = filter_excluded(paths)
    offending = [path for path in kept if not path.startswith(_GITHUB_PREFIX)]
    return kept, offending


def hotfix_allowed(head_ref: str, given: str) -> bool:
    """Whether `given` is the full SHA of the commit that `head_ref` names.

    Only 40 hexadecimal digits count: no short SHA, no name of a branch, no space around it.
    """
    if not re.fullmatch(r"[0-9a-f]{40}", given):
        return False
    done = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", "--end-of-options", f"{head_ref}^{{commit}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    return done.returncode == 0 and done.stdout.strip() == given


def check_yaml_paths(repo_root: Path, paths: list[str]) -> list[tuple[str, str]]:
    """Return (path, error) for every .yml/.yaml path that fails to parse."""
    import yaml

    failures: list[tuple[str, str]] = []
    for path in paths:
        if not path.endswith((".yml", ".yaml")):
            continue
        full_path = repo_root / path
        if not full_path.exists():
            continue  # deleted in the diff — nothing to parse
        try:
            yaml.safe_load(full_path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            failures.append((path, str(exc)))
    return failures


def main() -> int:
    """Parse CLI args and run the fast-lane diff-gate."""
    parser = argparse.ArgumentParser(
        description="Fast-lane diff-gate for publish:github:fast.",
    )
    parser.add_argument("base_ref", help="Base ref (the published GitHub main SHA).")
    parser.add_argument(
        "head_ref",
        nargs="?",
        default="HEAD",
        help="Head ref (default: HEAD).",
    )
    args = parser.parse_args()

    # A file name need not be UTF-8; escape what the terminal cannot show.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="backslashreplace")

    repo_root = Path.cwd()
    try:
        changed_paths = _git_diff_names(args.base_ref, args.head_ref)
    except GitDiffError as exc:
        print(f"fast_lane_gate: FAILED — {exc}")
        print(_FALLBACK_MESSAGE)
        return 1

    kept, offending = classify_paths(changed_paths)
    hotfix = bool(offending) and hotfix_allowed(
        args.head_ref,
        os.environ.get(_HOTFIX_VARIABLE, ""),
    )
    if hotfix:
        print(
            f"fast_lane_gate: EXCEPTION — {_HOTFIX_VARIABLE} names this commit; "
            f"{len(offending)} path(s) outside .github/ pass before the full pipeline has ended.",
        )
    elif offending:
        print("fast_lane_gate: FAILED — non-.github/ path(s) changed:")
        for path in offending:
            print(f"  {path}")
        print(_FALLBACK_MESSAGE)
        return 1

    # Only what GitHub runs. GitLab's files hold tags such as !reference, which the parser refuses.
    kept_for_yaml = [path for path in kept if path not in offending]
    yaml_failures = check_yaml_paths(repo_root, kept_for_yaml)
    if yaml_failures:
        print("fast_lane_gate: FAILED — invalid YAML in changed path(s):")
        for path, error in yaml_failures:
            print(f"  {path}: {error}")
        print(_FALLBACK_MESSAGE)
        return 1

    where = "let through by the exception" if hotfix else "all under .github/"
    print(f"fast_lane_gate: OK — {len(kept)} changed path(s), {where} and valid YAML.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
