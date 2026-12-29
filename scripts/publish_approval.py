#!/usr/bin/env python3
"""Show what waits for the owner's approval, and approve it. For the owner's hand only.

``PUBLISH_FILES.txt`` holds the SHA-256 of each file that the owner has approved for the public copy.
A file that is new or has another content stops the publish (``scripts/check_export.py``). The way
from there to an approval:

1. ``python3 scripts/publish_approval.py review`` names what is new or changed in ``HEAD``, or in the
   commit that is given. With ``--diff`` it shows the content too: a changed file as the difference
   to the approved content, a new one in full. ``--under docs/`` takes one part at a time. Of a
   picture git only says that it differs; look at it with ``git show COMMIT:PATH``.
2. ``python3 scripts/publish_approval.py approve COMMIT`` writes the content of that commit into the
   list. It takes the full number that the review prints, and never the working tree. The list has to
   be committed then.

``approve`` is for the owner alone, by hand, after looking at the review. Nothing automatic runs it.
It asks at a terminal and refuses without one, and in a CI job. That is a reminder and no lock:
who can write to the repository can also write the list, so a change of the list has to be looked
at like any other.

``exceptions`` prints the entries of ``PUBLISH_CHECK.toml`` that no longer hold, as they would have to
be. It writes nothing. Its SHA-256 values stand for private words, so its output stays on the machine.

Every message names a file as the check does, with ``***`` for a private word. Only ``review --diff``
shows content, which is its purpose.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_export import (
    LIST_FILE,
    SETTINGS_FILE,
    ExportError,
    FileList,
    digest,
    measure,
    read_private,
    read_tree,
    shown_path,
    write_list,
)
from publish_exclusions import is_published

COMMAND = "python3 scripts/publish_approval.py"


def _git(root: Path, *args: str) -> str | None:
    """Run git with the real objects and return its output; ``None`` if it failed."""
    done = subprocess.run(
        ["git", "--no-replace-objects", *args],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
        stdin=subprocess.DEVNULL,
    )
    return done.stdout.strip() if done.returncode == 0 else None


def _commit_id(root: Path, name: str) -> str:
    """Give the full number of a commit.

    Raises:
        ExportError: There is no such commit.
    """
    commit = _git(
        root,
        "rev-parse",
        "--verify",
        "--quiet",
        "--end-of-options",
        f"{name}^{{commit}}",
    )
    if commit is None:
        raise ExportError("there is no such commit")
    return commit


def published_files(root: Path, commit: str) -> dict[str, bytes]:
    """Give the content of each file that a publish of the commit would send."""
    return {path: data for path, data in read_tree(root, commit).items() if is_published(path)}


def waiting(files: dict[str, bytes], listed: FileList) -> dict[str, str]:
    """Give ``new`` or ``changed`` for each file that is not approved with its content, sorted."""
    return {
        path: "changed" if path in listed.approved else "new"
        for path, data in sorted(files.items())
        if listed.approved.get(path) != digest(data)
    }


def _with_approved_content(root: Path, paths: list[str], listed: FileList) -> set[str]:
    """Give the paths whose approved content git still has in the approved commit.

    The list is a text file. If it names a content that the commit does not have, the difference to
    the commit is not the difference to what was approved, and the file has to be shown in full.
    """
    if not paths or listed.commit is None:
        return set()
    try:
        before = read_tree(root, _commit_id(root, listed.commit))
    except ExportError:
        return set()
    return {path for path in paths if digest(before.get(path, b"")) == listed.approved[path]}


def _show(root: Path, commit: str, paths: list[str], listed: FileList) -> None:
    """Write the differences to the approved content, and the other files in full.

    Raises:
        ExportError: git failed, so not everything was shown.
    """
    known = _with_approved_content(root, [p for p in paths if p in listed.approved], listed)
    nothing = _git(root, "hash-object", "-t", "tree", "--stdin")
    for base, some in ((listed.commit, known), (nothing, set(paths) - known)):
        if not some:
            continue
        sys.stdout.flush()
        done = subprocess.run(
            [
                *("git", "--no-replace-objects", "--literal-pathspecs", "--no-pager", "diff"),
                *("--no-ext-diff", "--no-textconv", "--no-renames", "--no-color"),
                *(str(base), commit, "--", *sorted(some)),
            ],
            cwd=root,
            check=False,
        )
        if done.returncode != 0:
            raise ExportError("git could not show every difference")


def review(root: Path, name: str, under: str, diff: bool) -> int:
    """Print what waits for approval in a commit.

    Args:
        root (Path): The root of the repository, whose list counts.
        name (str): The commit.
        under (str): Only paths that begin with this.
        diff (bool): Show the content too.

    Returns:
        int: 0 if everything is approved, 1 if something waits.
    """
    settings, listed = read_private(root)
    commit = _commit_id(root, name)
    states = waiting(published_files(root, commit), listed)
    states = {path: state for path, state in states.items() if path.startswith(under)}
    for path, state in states.items():
        print(f"  {state}: {shown_path(path, settings)}")
    new = sum(state == "new" for state in states.values())
    print(f"{commit}: {new} new, {len(states) - new} changed since the approval")
    if not states:
        return 0
    if diff:
        _show(root, commit, list(states), listed)
    else:
        print(f"Look at them:          {COMMAND} review {commit} --diff | less")
        print(f"Then, the owner only:  {COMMAND} approve {commit}")
    return 1


def _at_a_terminal() -> bool:
    """Tell whether a person can read the question and answer it. A CI job is no person."""
    return not os.environ.get("CI") and sys.stdin.isatty() and sys.stdout.isatty()


def _asked(question: str) -> bool:
    """Ask the owner at a terminal.

    Raises:
        ExportError: There is no terminal, or this is a CI job.
    """
    if not _at_a_terminal():
        raise ExportError("only the owner approves, by hand at a terminal")
    print(question)
    return input("Type 'approve' to approve them: ") == "approve"


def approve(root: Path, commit: str) -> int:
    """Write the content of a commit into the list, after asking.

    Every published file of the commit is approved with its content there, and nothing else is. A
    path of the list that the commit does not have waits below the marker.

    Args:
        root (Path): The root of the repository.
        commit (str): The full number of the commit.

    Returns:
        int: 0 when the list is written.

    Raises:
        ExportError: The number is not that of a commit, nobody was asked, or the answer was no.
    """
    if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit) or _commit_id(root, commit) != commit:
        raise ExportError("approve needs the full number of the commit that was looked at")
    _, listed = read_private(root)
    files = published_files(root, commit)
    states = waiting(files, listed)
    new = sum(state == "new" for state in states.values())
    if not _asked(
        f"This approves {len(files)} files as they are in {commit}:\n"
        f"{new} new, {len(states) - new} changed, the others as before.\n"
        "Only the owner does this, after looking at each difference.",
    ):
        raise ExportError("nothing was approved")
    approved = {path: digest(data) for path, data in files.items()}
    later = (listed.new | listed.approved.keys()) - approved.keys()
    text = write_list(FileList(approved, frozenset(later), commit))
    (root / LIST_FILE).write_text(text, encoding="utf-8")
    print(f"{LIST_FILE} is written. Commit it.")
    return 0


def exceptions(root: Path, name: str) -> int:
    """Print the entries of the settings that do not hold in a commit, as they would have to be.

    Returns:
        int: 0 if all hold, 1 if one does not.
    """
    settings, _ = read_private(root)
    files = read_tree(root, _commit_id(root, name))
    measured = measure(files, settings)
    other = {pair: there for pair, there in measured.items() if there != settings.allowed[pair]}
    print(
        f"{SETTINGS_FILE}: {len(other)} of {len(settings.allowed)} exceptions do not hold;"
        f" {len(settings.allowed) - len(measured)} not looked at, as the commit has no such file",
    )
    for (kind, path), (count, sha) in other.items():
        print(f'{json.dumps(path)} = {{ count = {count}, sha256 = "{sha}" }}  # {kind}')
    return 1 if other else 0


def main(argv: list[str] | None = None) -> int:
    """Run one of the three commands.

    Returns:
        int: 0 if nothing is left to do, 1 if something waits, 2 if the command could not be done.
    """
    parser = argparse.ArgumentParser(description="Show what waits for approval, and approve it.")
    commands = parser.add_subparsers(dest="command", required=True)
    look = commands.add_parser("review", help="name what is new or changed since the approval")
    look.add_argument("commit", nargs="?", default="HEAD")
    look.add_argument("--diff", action="store_true", help="show the content too")
    look.add_argument("--under", default="", metavar="PREFIX", help="only paths that begin so")
    say = commands.add_parser("approve", help="for the owner only, by hand, after the review")
    say.add_argument("commit", help="the full number of the commit that was looked at")
    print_them = commands.add_parser("exceptions", help="print the exceptions that do not hold")
    print_them.add_argument("commit", nargs="?", default="HEAD")
    args = parser.parse_args(argv)
    root = Path.cwd()
    try:
        match args.command:
            case "review":
                return review(root, args.commit, args.under, args.diff)
            case "approve":
                return approve(root, args.commit)
            case _:
                return exceptions(root, args.commit)
    except ExportError as error:
        print(f"publish_approval: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
