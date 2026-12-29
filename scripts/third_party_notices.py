#!/usr/bin/env python3
"""Write or check ``THIRD_PARTY_NOTICES``, the licence texts that every wheel carries.

The compiled extension links Rust crates statically, so their licences ask for their
notices in the wheel. This script takes the list of crates from ``cargo tree`` with the
versions of ``Cargo.lock`` and the texts from the sources of the crates::

    python3 scripts/third_party_notices.py --write    # after a change of Cargo.lock
    python3 scripts/third_party_notices.py --check    # in CI

**Which crates.** Those that a wheel of any platform in ``TARGETS`` links, with the
features that maturin switches on. Build scripts, procedural macros and what only they
need are not in the wheel and not in the file.

**Which licence.** Where a crate offers several, the first of ``PREFERENCE`` that it
offers and whose text it ships.

**Which text.** The file of the crate, word for word. Crates with the same text share a
section. ``scripts/third_party_notices.toml`` holds what no crate source gives: notices
of ported code, texts for the crates that ship none, and a decision about every file
with a further notice.

**Notices inside the code.** Some sources name a copyright holder of their own, for a part
that comes from elsewhere. Each holder that a comment line below ``src`` names must stand in
the notices of the crate or in an entry of the TOML file, with the text to add or the reason
why none is owed. Not found that way: a comment behind code, a file outside ``src``, and an
origin without a copyright line, such as "a port of". Entries for those are made by hand.

**The standard library of Rust** is linked as well, but is not in ``Cargo.lock``. Its
section is kept by hand in the TOML file, for one version of Rust. The check compares that
version with the one that each wheel build names (``RUST_PLACES``).

**What fails**, for both commands: a licence that is not in ``PREFERENCE``, a crate
without a text, a file or a holder with a further notice that the TOML file does not name,
and an entry there that fits no linked crate or its files any more. ``--check`` also fails when the file
differs from what ``--write`` would write. Versions are in the file only where a
notice needs one, so that most updates without a new crate or text pass; the software bill
of materials in the wheel has them all.

Exit codes: 0 all good, 1 a finding, which is printed.
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any, NamedTuple

REPO = Path(__file__).resolve().parents[1]
NOTICES = REPO / "THIRD_PARTY_NOTICES"
DATA = REPO / "scripts" / "third_party_notices.toml"

# Where the wheel builds name their version of Rust.
RUST_PLACES = {
    "scripts/dev_wheel_build.sh": r"^RUST_VERSION=(\S+)$",
    # The image in which scripts/rc_wheel_publish.sh builds.
    ".gitlab/docker/Dockerfile.ci": r"^ARG RUST_VERSION=(\S+)$",
    ".github/workflows/build-wheels.yml": r"^\s+rust-toolchain: \"?([^\s\"]+)\"?$",
}

# One per platform of the wheels in .github/workflows/build-wheels.yml.
TARGETS = (
    "x86_64-unknown-linux-gnu",
    "aarch64-unknown-linux-gnu",
    "aarch64-apple-darwin",
    "x86_64-apple-darwin",
    "x86_64-pc-windows-msvc",
)

# Licence ids in the order in which one is chosen, each with the pattern of the file
# that holds its text next to others.
PREFERENCE = {
    "MIT": r"mit",
    "BSD-2-Clause": r"bsd",
    "Zlib": r"zlib",
    "Apache-2.0": r"apache",
}
# A licence that is offered beside another one and never chosen.
OTHER_CHOICES = {"Unlicense": r"^unlicense"}

_NOTICE_FILE = re.compile(r"licen[sc]e|^copying|^copyright|^notice", re.IGNORECASE)
# A comment such as "Copyright (c) 2015-2020 by Some Name" or "copyright Some Name".
_HOLDER = re.compile(
    r"^\s*(?://|/?\*).*?(?:copyright(?:\s*(?:\(c\)|©))?|\(c\)|©)\s*"
    r"(?:\d{4}[\s\d,–-]*(?:present\s+)?(?:by\s+)?|(?-i:(?=[A-Z][a-z])))"
    r"(?P<holder>[^\W\d].*)",
    re.IGNORECASE,
)
_PLAIN_FILE = re.compile(r"^(licen[sc]e|copying)(\.(md|txt))?$", re.IGNORECASE)

_RULE = "-" * 78
_HEAD = """\
Third-party notices of spectrafit-core

The project itself is under the licence in LICENSE. This file holds the notices of the code that
is ported into it and of the Rust crates that are linked into the compiled extension of the wheels.
Not every wheel links every crate: some are for one platform only. The source of a crate is at
https://crates.io/crates/ followed by its name.
The standard library of Rust is linked too and has a section of its own.

Written by scripts/third_party_notices.py; do not edit it by hand.
"""


class Refusal(Exception):
    """The notices cannot be written, or are not up to date."""


class Crate(NamedTuple):
    """A crate from the registry that a wheel links."""

    name: str
    version: str
    licence: str
    folder: Path

    @property
    def key(self) -> str:
        """Name and version, as the TOML file writes them."""
        return f"{self.name} {self.version}"


def _cargo(*args: str) -> str:
    done = subprocess.run(["cargo", *args], cwd=REPO, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise Refusal(f"cargo {args[0]} failed:\n{done.stderr.strip()}")
    return done.stdout


def linked_crates() -> list[Crate]:
    """List the registry crates that a wheel links, over all platforms.

    Returns:
        The crates, sorted by name and version.

    Raises:
        Refusal: If cargo fails or a tree was not read.
    """
    maturin = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["tool"][
        "maturin"
    ]
    linked: set[str] = set()
    for target in TARGETS:
        tree = _cargo(
            *("tree", "--locked", "--manifest-path", maturin["manifest-path"], "--target", target),
            *("--features", ",".join(maturin["features"])),
            *("--edges", "normal,no-proc-macro", "--prefix", "none", "--format", "{p}"),
        )
        crates = {
            " ".join(line.split()[:2]).replace(" v", " ") for line in tree.splitlines() if line
        }
        # pyo3 is always there, so a tree without it was not read.
        if not any(crate.startswith("pyo3 ") for crate in crates):
            raise Refusal(f"no dependency tree for {target}")
        linked |= crates
    packages = json.loads(_cargo("metadata", "--locked", "--format-version", "1"))["packages"]
    return sorted(
        Crate(p["name"], p["version"], p["license"] or "", Path(p["manifest_path"]).parent)
        for p in packages
        if p["source"] is not None and f"{p['name']} {p['version']}" in linked
    )


def _files(crate: Crate) -> list[str]:
    return sorted(
        entry.name
        for entry in crate.folder.iterdir()
        if entry.is_file() and _NOTICE_FILE.search(entry.name)
    )


def _read(crate: Crate, file: str) -> str:
    """Read a file of a crate.

    Raises:
        Refusal: If the file is a link to a place outside the crate, whose content would
            otherwise get into the notices.
    """
    path = crate.folder / file
    if not path.resolve().is_relative_to(crate.folder.resolve()):
        raise Refusal(f"{crate.key}: {file} lies outside the crate")
    return path.read_text(encoding="utf-8")


def _tidy(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.splitlines()).strip("\n")


def choose(crate: Crate, files: list[str]) -> tuple[str, str | None]:
    """Choose the licence of a crate and the file with its text.

    Args:
        crate: The crate.
        files: Names of its files that may hold a notice.

    Returns:
        The licence id, and the file or ``None`` if the crate ships no text.

    Raises:
        Refusal: If an id of the licence expression is not known here.
    """
    offered = re.split(r"\s+OR\s+|/", crate.licence)
    if unknown := [x for x in offered if x not in PREFERENCE and x not in OTHER_CHOICES]:
        raise Refusal(f"{crate.key}: licence {' OR '.join(unknown) or '(none)'} needs a decision")
    allowed = [licence for licence in PREFERENCE if licence in offered]
    if not allowed:
        raise Refusal(f"{crate.key}: licence {crate.licence} needs a decision")
    for licence in allowed:
        for name in files:
            if re.search(PREFERENCE[licence], name, re.IGNORECASE):
                return licence, name
    plain = [name for name in files if _PLAIN_FILE.search(name)]
    return allowed[0], plain[0] if plain and len(offered) == 1 else None


def _further(crate: Crate, files: list[str], chosen: str | None) -> list[str]:
    """The files that are neither the chosen text nor the text of another choice."""
    others = [*PREFERENCE.values(), *OTHER_CHOICES.values()]
    dual = len(re.split(r"\s+OR\s+|/", crate.licence)) > 1
    return [
        name
        for name in files
        if name != chosen and not (dual and any(re.search(o, name, re.IGNORECASE) for o in others))
    ]


def _code_lines(crate: Crate, file: str) -> list[str]:
    """The lines of a source file without the signs of a comment."""
    lines = _read(crate, file).splitlines() if (crate.folder / file).is_file() else []
    return [re.sub(r"^\s*(//[/!]?|/?\*+/?)|\*/\s*$", "", line).strip() for line in lines]


def holders(crate: Crate) -> dict[str, str]:
    """Find the copyright holders that the comments of a crate name.

    Args:
        crate: The crate.

    Returns:
        Each holder with the first file that names it.

    Raises:
        Refusal: If a source file is a link to a place outside the crate.
    """
    found: dict[str, str] = {}
    for path in sorted((crate.folder / "src").rglob("*.rs")):
        file = path.relative_to(crate.folder).as_posix()
        for line in _read(crate, file).splitlines():
            if match := _HOLDER.match(line):
                name = re.split(r"\.(?:\s|$)|<|\*/", match["holder"])[0].strip()
                found.setdefault(name, file)
    return found


def _inside(
    crate: Crate,
    entries: list[dict[str, Any]],
    own: str,
) -> tuple[list[tuple[str, str]], list[str]]:
    """The sections for the notices inside the code of a crate, and the findings."""
    sections: list[tuple[str, str]] = []
    findings: list[str] = []
    settled = own
    for entry in entries:
        # A text from elsewhere has its source, and only the marker is in the crate.
        expected = entry["marker"] if "source" in entry or "text" not in entry else entry["text"]
        code = _code_lines(crate, entry["file"])
        gone = [x for x in expected.splitlines() if not any(x.strip() in line for line in code)]
        if gone:
            findings.append(f"{crate.key}: {entry['file']} no longer holds '{gone[0].strip()}'")
            continue
        settled += "\n" + entry.get("marker", "") + "\n" + entry.get("text", "")
        if "text" in entry:
            reason = entry["reason"].replace("{version}", crate.version)
            sections.append((reason, _tidy(entry["text"])))
    findings += [
        f"{crate.key}: {file} names the copyright holder '{name}'; add it to {DATA.name}"
        for name, file in holders(crate).items()
        if name.lower() not in settled.lower()
    ]
    return sections, findings


def check_rust(data: dict[str, Any], root: Path = REPO) -> None:
    """Compare the version of the standard library section with the wheel builds.

    Args:
        data: The content of the TOML file.
        root: The folder of the repository.

    Raises:
        Refusal: If a wheel build uses another version, or names none.
    """
    noted = data.get("standard_library", {}).get("rust", "no version")
    findings = []
    for place, pattern in RUST_PLACES.items():
        used = re.findall(pattern, (root / place).read_text(encoding="utf-8"), re.MULTILINE)
        if used != [noted]:
            findings.append(
                f"{place} builds with Rust {', '.join(used) or 'of no fixed version'}, but the "
                f"standard library section in {DATA.name} is for {noted}; compare it with "
                "share/doc/rust/COPYRIGHT-library.html of the new toolchain",
            )
    if findings:
        raise Refusal("\n".join(findings))


def render(crates: list[Crate], data: dict[str, Any]) -> str:
    """Write the notices.

    Args:
        crates: The linked crates.
        data: The content of the TOML file.

    Returns:
        The text of ``THIRD_PARTY_NOTICES``.

    Raises:
        Refusal: If a crate has no text or needs a decision, or an entry of ``data``
            fits no crate. All these findings are named at once. A file that is a link
            to a place outside its crate is refused at once.
    """
    supplied = {key: entry for entry in data.get("supplied", []) for key in entry["crates"]}
    further = {(entry["crate"], entry["file"]): entry for entry in data.get("further", [])}
    inside: dict[str, list[dict[str, Any]]] = {}
    for entry in data.get("inside", []):
        inside.setdefault(entry["crate"], []).append(entry)
    unused = {*supplied, *further, *inside}
    findings: list[str] = []
    texts: dict[tuple[str, str], list[str]] = {}
    extra: dict[tuple[str, str], list[str]] = {}
    for crate in crates:
        files = _files(crate)
        try:
            licence, chosen = choose(crate, files)
        except Refusal as refusal:
            findings.append(str(refusal))
            continue
        if chosen is not None:
            text = _read(crate, chosen)
        elif crate.key in supplied:
            text = supplied[crate.key]["text"]
            unused.discard(crate.key)
        else:
            findings.append(f"{crate.key}: no text of its licence {licence}; add it to {DATA.name}")
            continue
        names = texts.setdefault((licence, _tidy(text)), [])
        if crate.name not in names:
            names.append(crate.name)
        own, sections = text, []
        for name in _further(crate, files, chosen):
            entry = further.get((crate.name, name))
            if entry is None:
                findings.append(
                    f"{crate.key}: {name} holds a further notice; add it to {DATA.name}",
                )
                continue
            unused.discard((crate.name, name))
            if entry["include"]:
                notice = _read(crate, name)
                own += "\n" + notice
                sections.append(
                    (entry["reason"].replace("{version}", crate.version), _tidy(notice)),
                )
        unused.discard(crate.name)
        found, missing = _inside(crate, inside.get(crate.name, []), own)
        findings += missing
        for section in [*sections, *found]:
            names = extra.setdefault(section, [])
            if crate.name not in names:
                names.append(crate.name)
    findings += [
        f"{DATA.name}: {' '.join(x) if isinstance(x, tuple) else x} fits no linked crate"
        for x in sorted(unused, key=str)
    ]
    if findings:
        raise Refusal("\n".join(findings))
    sections = [(f"{e['title']}\n{e['where']}", _tidy(e["text"])) for e in data.get("ported", [])]
    if library := data.get("standard_library"):
        title = f"The standard library of Rust {library['rust']}\n{library['where']}"
        sections.append((title, _tidy(library["text"])))
    crate_sections = [
        (f"{', '.join(names)}\nLicence: {lic}", text) for (lic, text), names in texts.items()
    ]
    notices = [
        (f"{', '.join(names)}, further notice\n{why}", text) for (why, text), names in extra.items()
    ]
    sections += sorted([*crate_sections, *notices], key=lambda section: section[0].lower())
    return _HEAD + "".join(f"\n{_RULE}\n{title}\n\n{text}\n" for title, text in sections)


def for_log(text: str) -> str:
    """Make text that comes from a crate safe for the log of a CI job.

    A runner obeys lines that begin with ``::`` and, anywhere in a line, ``##[``. A terminal
    obeys control characters. So a blank goes into both signs, and a character that cannot be
    printed is written as its escape sequence.

    Args:
        text: The text, of one or more lines.

    Returns:
        The text with the same lines, without commands.
    """
    shown = "".join(
        c if c == "\n" or c.isprintable() else c.encode("unicode_escape").decode() for c in text
    )
    return re.sub(r"^( *):(?=:)", r"\1: ", shown.replace("##[", "# #["), flags=re.MULTILINE)


def main(argv: list[str] | None = None) -> int:
    """Run the command line.

    Args:
        argv: Arguments, by default those of the process.

    Returns:
        The exit code.
    """
    parser = argparse.ArgumentParser(description="Write or check THIRD_PARTY_NOTICES.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="write the file")
    mode.add_argument("--check", action="store_true", help="fail when the file is not up to date")
    args = parser.parse_args(argv)
    try:
        crates = linked_crates()
        data = tomllib.loads(DATA.read_text(encoding="utf-8"))
        check_rust(data)
        wanted = render(crates, data)
    except Refusal as refusal:
        print(for_log(f"ERROR third_party_notices: {refusal}"), file=sys.stderr)
        return 1
    if args.write:
        NOTICES.write_text(wanted, encoding="utf-8")
    elif (found := NOTICES.read_text(encoding="utf-8")) != wanted:
        diff = difflib.unified_diff(
            found.splitlines(),
            wanted.splitlines(),
            "in the repository",
            "wanted",
            n=0,
            lineterm="",
        )
        print(for_log("\n".join(list(diff)[:40])), file=sys.stderr)
        print(
            "ERROR third_party_notices: THIRD_PARTY_NOTICES does not fit Cargo.lock; "
            "run python3 scripts/third_party_notices.py --write",
            file=sys.stderr,
        )
        return 1
    print(f"THIRD_PARTY_NOTICES: {len(crates)} linked crates")
    return 0


if __name__ == "__main__":
    sys.exit(main())
