#!/usr/bin/env python3
"""Show what waits for the owner's approval, and approve it. For the owner's hand only.

Two things need the owner: a file that becomes public for the first time, and a file for which
``scripts/check_export.py`` has an exception that no longer holds. A changed file that is public
already passes when that check finds nothing in it. The way to an approval:

1. ``python3 scripts/publish_approval.py review`` looks at ``HEAD``, or at the commit that is given. It
   names what waits and, at a terminal, writes a page (``scripts/approval_page.py``) into a private
   folder for temporary files and opens it. ``--page FILE`` writes it to that file and opens nothing.
   ``--notes FILE`` adds sentences from a JSON file, by path; the one under ``""`` stands at the top.
   With ``--diff`` it prints the differences instead, and ``--under docs/`` takes one part at a time.
2. ``python3 scripts/publish_approval.py approve COMMIT`` writes the files of that commit into
   ``PUBLISH_FILES.txt`` and brings the exceptions in ``PUBLISH_CHECK.toml`` up to date. It takes the
   full number that the review prints, and never the working tree. Both files have to be committed
   then. A finding without any exception cannot be approved: repair it, or write an exception with its
   reason by hand.

``approve`` is for the owner alone, by hand, after looking at the review. Nothing automatic runs it.
It asks at a terminal and refuses without one, and in a CI job. That is a reminder and no lock:
who can write to the repository can also write the list, so a change of the list has to be looked
at like any other.

``exceptions`` prints the entries of ``PUBLISH_CHECK.toml`` that no longer hold, as they would have to
be. It writes nothing. Its SHA-256 values stand for private words, so its output stays on the machine.

Every message names a file as the check does, with ``***`` for a private word. Only ``review --diff``
and the page show content, which is their purpose.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import webbrowser
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from approval_page import Entry, Place, render
from check_export import (
    DIST_INFO,
    LIST_FILE,
    SETTINGS_FILE,
    Allowance,
    ExportError,
    FileList,
    Settings,
    digest,
    load_settings,
    measure,
    places,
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


class Findings(NamedTuple):
    """What the check finds in the published files of a commit.

    Attributes:
        renew (dict[tuple[str, str], Allowance]): What is there now, by kind and path, where an
            exception no longer holds; a count of 0 if nothing is left to except.
        open (dict[str, list[tuple[str, int]]]): Kind and line of the findings without an exception,
            by path.
    """

    renew: dict[tuple[str, str], Allowance]
    open: dict[str, list[tuple[str, int]]]


def look(files: dict[str, bytes], settings: Settings) -> Findings:
    """Search the published files, with the exceptions of the settings applied."""
    there = measure(files, settings)
    nothing = Allowance(0, digest(b""))
    renew = {
        pair: there.get(pair, nothing)
        for pair, allowed in settings.allowed.items()
        if there.get(pair, nothing) != allowed and not pair[1].startswith(DIST_INFO)
    }
    left = {
        path: [
            (kind, at)
            for kind, at in places(path, data, settings)
            if (kind, path) not in settings.allowed
        ]
        for path, data in files.items()
    }
    return Findings(renew, {path: found for path, found in left.items() if found})


_KIND_LINE = re.compile(r'kind = "([^"]+)"')
_FILE_LINE = re.compile(r'("(?:[^"\\]|\\.)*") = \{ count = \d+, sha256 = "[0-9a-f]{64}" \}(.*)')


def renewed(text: str, renew: dict[tuple[str, str], Allowance]) -> str:
    """Bring the exceptions in the text of the settings up to date; one without a finding leaves.

    Raises:
        ExportError: The text is not laid out as expected, so the result would not hold.
    """
    kind = ""
    lines = []
    for line in text.split("\n"):
        if head := _KIND_LINE.fullmatch(line):
            kind = head[1]
        entry = _FILE_LINE.fullmatch(line)
        now = renew.get((kind, json.loads(entry[1]))) if entry else None
        if entry is None or now is None:
            lines.append(line)
        elif now.count:
            lines.append(
                f'{entry[1]} = {{ count = {now.count}, sha256 = "{now.sha256}" }}{entry[2]}',
            )
    result = "\n".join(lines)
    wanted = load_settings(text).allowed | renew
    if load_settings(result).allowed != {pair: is_ for pair, is_ in wanted.items() if is_.count}:
        raise ExportError(f"the exceptions in {SETTINGS_FILE} have to be renewed by hand")
    return result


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


def _bases(root: Path, paths: list[str], listed: FileList) -> dict[str, str]:
    """Give for each path what it is compared with: the approved commit, or nothing at all."""
    known = _with_approved_content(root, [p for p in paths if p in listed.approved], listed)
    nothing = _git(root, "hash-object", "-t", "tree", "--stdin")
    return {path: str(listed.commit if path in known else nothing) for path in paths}


def _difference(root: Path, base: str, commit: str, paths: list[str]) -> str:
    """Give the difference of files as text, whatever the settings of git are.

    Raises:
        ExportError: git failed, so not everything would be shown.
    """
    done = subprocess.run(
        [
            *("git", "--no-replace-objects", "--literal-pathspecs", "--no-pager", "diff"),
            *("--no-ext-diff", "--no-textconv", "--no-renames", "--no-color"),
            *(base, commit, "--", *paths),
        ],
        cwd=root,
        capture_output=True,
        check=False,
    )
    if done.returncode != 0:
        raise ExportError("git could not show every difference")
    return done.stdout.decode("utf-8", "replace")


def _notes(path: str | None) -> dict[str, str]:
    """Read the sentences of the author.

    Raises:
        ExportError: The file is no JSON object with a text for each path.
    """
    if path is None:
        return {}
    try:
        notes = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ExportError("the notes cannot be read") from None
    if not isinstance(notes, dict) or not all(isinstance(text, str) for text in notes.values()):
        raise ExportError("the notes have to be a text for each path")
    return notes


def _page(
    root: Path,
    commit: str,
    files: dict[str, bytes],
    states: dict[str, str],
    found: Findings,
    notes: dict[str, str],
) -> str:
    """Write the page of a commit."""
    settings, listed = read_private(root)
    touched = {path for _, path in found.renew if path in files}
    paths = sorted({*states, *found.open, *touched})
    bases = _bases(root, paths, listed)
    entries = []
    for path in paths:
        now = {kind: there for (kind, at), there in found.renew.items() if at == path}
        marks = [Place(kind, line, False) for kind, line in found.open.get(path, [])]
        marks += [
            Place(k, line, True) for k, line in places(path, files[path], settings) if k in now
        ]
        entries.append(
            Entry(
                path=shown_path(path, settings),
                new=states.get(path) == "new",
                places=tuple(marks),
                dropped=tuple(sorted(kind for kind, there in now.items() if not there.count)),
                diff=_difference(root, bases[path], commit, [path]),
                data=files[path],
                note=notes.get(path, ""),
            ),
        )
    gone = [shown_path(path, settings) for path in sorted(listed.approved.keys() - files.keys())]
    command = f"cd {shlex.quote(str(root))} && {COMMAND} approve {commit}"
    waits = "new" in states.values() or found.renew
    return render(
        commit,
        entries,
        gone,
        command if waits and not found.open else None,
        notes.get("", ""),
    )


def review(
    root: Path,
    name: str,
    under: str = "",
    diff: bool = False,
    page: str | None = None,
    notes: str | None = None,
) -> int:
    """Name what waits for the owner in a commit, and show it.

    Args:
        root (Path): The root of the repository, whose list and settings count.
        name (str): The commit.
        under (str): Only paths that begin with this; no page then.
        diff (bool): Print the content instead of writing the page.
        page (str | None): Where to write the page. Without it, a page is written and opened only at
            a terminal.
        notes (str | None): A JSON file with a sentence for each path.

    Returns:
        int: 0 if nothing waits for the owner, 1 if something does.
    """
    settings, listed = read_private(root)
    commit = _commit_id(root, name)
    files = published_files(root, commit)
    every, found = waiting(files, listed), look(files, settings)
    states = {path: state for path, state in every.items() if path.startswith(under)}
    for path, state in states.items():
        print(f"  {state}: {shown_path(path, settings)}")
    for path, marks in found.open.items():
        for kind, line in marks:
            print(f"  NOT ALLOWED: {kind}: {shown_path(path, settings)}" + f":{line}" * bool(line))
    for kind, path in found.renew:
        print(f"  exception to renew: {kind}: {shown_path(path, settings)}")
    new = sum(state == "new" for state in states.values())
    print(
        f"{commit}: {new} new, {len(states) - new} changed since the approval,"
        f" {len(found.renew)} exception(s) to renew, {len(found.open)} file(s) with a finding",
    )
    waits = bool(new or found.renew or found.open)
    if diff:
        bases = _bases(root, list(states), listed)
        for base in dict.fromkeys(bases.values()):
            print(_difference(root, base, commit, [p for p in states if bases[p] == base]), end="")
        return int(waits)
    if page is None and not under and states and _at_a_terminal():
        folder = tempfile.mkdtemp(prefix="publish-review-")
        target = Path(folder) / f"{commit[:12]}.html"
    else:
        target = Path(page) if page else None
    if target:
        text = _page(root, commit, files, every, found, _notes(notes))
        target.write_text(text, encoding="utf-8")
        print(f"The page: {target}")
        if page is None:
            webbrowser.open(target.as_uri())
    if waits and not found.open:
        print(f"After looking, the owner only:  {COMMAND} approve {commit}")
    elif not waits:
        print("Nothing waits for the owner.")
    return int(waits)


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
    """Write the files of a commit into the list and renew the exceptions, after asking.

    Every published file of the commit is approved, and nothing else is. A path of the list that the
    commit does not have waits below the marker.

    Args:
        root (Path): The root of the repository.
        commit (str): The full number of the commit.

    Returns:
        int: 0 when both files are written.

    Raises:
        ExportError: The number is not that of a commit, a finding has no exception, nobody was asked,
            or the answer was no.
    """
    if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit) or _commit_id(root, commit) != commit:
        raise ExportError("approve needs the full number of the commit that was looked at")
    settings, listed = read_private(root)
    files = published_files(root, commit)
    states, found = waiting(files, listed), look(files, settings)
    if found.open:
        raise ExportError(
            f"{len(found.open)} file(s) have a finding without an exception; see the review",
        )
    before = (root / SETTINGS_FILE).read_text(encoding="utf-8")
    text = renewed(before, found.renew)
    new = sum(state == "new" for state in states.values())
    if not _asked(
        f"This approves {len(files)} files as they are in {commit}:\n"
        f"{new} new, {len(states) - new} changed, the others as before, and"
        f" {len(found.renew)} exception(s) of the check renewed.\n"
        "Only the owner does this, after looking at the review.",
    ):
        raise ExportError("nothing was approved")
    approved = {path: digest(data) for path, data in files.items()}
    later = (listed.new | listed.approved.keys()) - approved.keys()
    listing = write_list(FileList(approved, frozenset(later), commit))
    (root / SETTINGS_FILE).write_text(text, encoding="utf-8")
    (root / LIST_FILE).write_text(listing, encoding="utf-8")
    print(f"{LIST_FILE} and {SETTINGS_FILE} are up to date. Commit both.")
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
    see = commands.add_parser("review", help="name what is new or changed since the approval")
    see.add_argument("commit", nargs="?", default="HEAD")
    see.add_argument("--diff", action="store_true", help="print the content, without a page")
    see.add_argument("--page", metavar="FILE", help="write the page there and do not open it")
    see.add_argument("--notes", metavar="FILE", help="a JSON file with a sentence for each path")
    see.add_argument("--under", default="", metavar="PREFIX", help="only paths that begin so")
    say = commands.add_parser("approve", help="for the owner only, by hand, after the review")
    say.add_argument("commit", help="the full number of the commit that was looked at")
    print_them = commands.add_parser("exceptions", help="print the exceptions that do not hold")
    print_them.add_argument("commit", nargs="?", default="HEAD")
    args = parser.parse_args(argv)
    root = Path.cwd()
    try:
        match args.command:
            case "review":
                return review(root, args.commit, args.under, args.diff, args.page, args.notes)
            case "approve":
                return approve(root, args.commit)
            case _:
                return exceptions(root, args.commit)
    except ExportError as error:
        print(f"publish_approval: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
