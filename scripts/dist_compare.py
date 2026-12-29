#!/usr/bin/env python3
"""Compare the files of a build with the commit they are built from.

A package on an index is public for good. Before the upload every file of every wheel and of the sdist
has to be explained by the released commit, so nothing gets in that was not looked at there. No list of
private words is needed for that.

Three kinds of file are told apart:

* **Copied** files have the same bytes as a file of the commit. In a wheel that is the same path below
  ``python/``, or a file that ``license-files`` names; in an sdist it is the same path. The files are
  read from git and not from the working tree, which can have other line endings.
* **Generated** files are few, and each has a check. ``METADATA`` and ``PKG-INFO`` have to be what
  ``pyproject.toml``, ``README.md``, the version and the source commit give. ``WHEEL`` has known keys.
  ``RECORD`` is computed again. The list of components (SBOM) has known fields; its crates, versions and
  checksums are those of ``Cargo.lock``. In an sdist ``pyproject.toml`` may differ by the stamp of
  ``stamp_dev_version.py`` alone, and ``Cargo.lock`` by whole packages that maturin leaves out. Every
  other file there, ``Cargo.toml`` too, is a copied one.
* The **compiled** part cannot be derived. It is searched for paths of a home or build folder, for the
  servers of addresses, for IP addresses and for names of private networks. The folders of the build
  are allowed, and in the folder of cargo only the crates of ``Cargo.lock``.

A third-party crate chooses the text of its own author, description and addresses in the SBOM. That text
is not in the commit. It is searched like the compiled part, but any server is allowed in an address.

A missing, additional or second file, a link, and a name that leaves its folder are refused as well. An
sdist has to hold the Python package, the main crate and every own crate it depends on. Between, before
and behind the files of an archive nothing may stand. Not looked at are the times, the permissions and a
few more numbers in the headers of the archives.

The message names file, kind and place and never the text that was found, because the log can be public.
A name that is not in the commit is not shown either; the message has the number of the entry then.

``dist_compare.py DIR --commit REV [--version V] [--source-commit URL] [--checkout DIR]`` looks at every
file of ``DIR``. Without ``--version`` it is the one of ``pyproject.toml``. ``--checkout`` is the folder of
the build if that is not one of the public runners.

Standard library only. Exit codes: 0 all files are explained, 1 refused, 2 wrong usage.
"""

from __future__ import annotations

import argparse
import base64
import csv
import email.utils
import hashlib
import io
import json
import re
import stat
import struct
import sys
import tarfile
import tomllib
import zipfile
import zlib
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any, NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_export import ExportError, read_tree
from release_check import index_spelling
from stamp_dev_version import Refusal, stamped_project

PACKAGE = "spectrafit_core"
PROJECT_KEYS = frozenset(
    [
        "name",
        "version",
        "description",
        "readme",
        "license",
        "license-files",
        "authors",
        "maintainers",
        "keywords",
        "classifiers",
        "requires-python",
        "dependencies",
        "urls",
        "optional-dependencies",
    ],
)
"""The keys of ``[project]`` that :func:`expected_metadata` turns into headers."""

HOSTS = frozenset({"github.com"})
"""The servers that the compiled part may name: Rust's own messages ask for a report there."""


class Place(NamedTuple):
    """The two folders of a build whose paths stay in its files.

    Attributes:
        checkout: The folder of the repository, with forward slashes.
        cargo: The home of cargo, with forward slashes.
    """

    checkout: str
    cargo: str


_WORK = "runner/work/SpectraFit-Core/SpectraFit-Core"
_LINUX_HOMES, _USERS = "/home", "/Users"
PUBLIC_RUNNERS = (
    # The Linux build runs in a container of its own, whose user is root.
    Place(f"{_LINUX_HOMES}/{_WORK}", "/root/.cargo"),
    Place(f"{_USERS}/{_WORK}", f"{_USERS}/runner/.cargo"),
    Place("D:/a/SpectraFit-Core/SpectraFit-Core", f"C:{_USERS}/runneradmin/.cargo"),
)

_CRATES_IO = "https://github.com/rust-lang/crates.io-index"
_COMPILED = re.compile(rf"{PACKAGE}/_core\.(?:abi3\.so|pyd)")
_PACKAGE_NAME = re.compile(rf"{PACKAGE}-[0-9a-z.]+(?:-cp\d+-abi3-[a-z0-9_]+\.whl|\.tar\.gz)")
_WHEEL_NAME = re.compile(rf"{PACKAGE}-([^-]+)-([^-]+)-([^-]+)-([^-]+)\.whl")
_GENERATOR = re.compile(r"maturin \([0-9]+\.[0-9]+\.[0-9]+\)")
_LICENCE = re.compile(r"[A-Za-z0-9.+-]+|[()]")
# A random UUID (version 4) says nothing. One of version 1 holds the address of the network card.
_SERIAL = re.compile(
    r"urn:uuid:[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}",
)
_PACKAGE_START = "[[package]]\n"

# ``/u/`` is only three bytes, and machine code holds them by chance: the distance of a call was
# ``/U\``. So the start of a name has to follow, four characters long.
_PRIVATE_PATH = re.compile(
    r"(?i)[a-z]:/+(?:users|a)/|/(?:home|users|root|builds|mnt|srv|var/folders|__w|data|scratch|tmp)/"
    r"|/u/(?=[a-z0-9._/-]{4})",
)
_REGISTRY = re.compile(r"/registry/src/index\.crates\.io-[0-9a-f]{16}/([A-Za-z0-9_.+-]+)/")
_OWN_FOLDER = re.compile(r"/(?:crates/spectrafit-[a-z-]+|target/(?:[a-z0-9_-]+/)?release)/")
_ADDRESS = re.compile(r"(?i)[a-z][a-z0-9+.]+://([a-z0-9._~%:@\[\]-]{2,})")
_IP = re.compile(
    r"(?<![\w.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\w.])",
)
_PRIVATE_NAME = re.compile(
    r"(?i)[a-z0-9-]{2,}\.(?:internal|intranet|local|localdomain|lan|corp)(?![\w-])",
)
_WIDE = re.compile(rb"(?:[\x20-\x7e]\0){6,}")


class Origin(NamedTuple):
    """What the build was made from.

    Attributes:
        tree: The files of the commit by path.
        version: The version of the packages, in the spelling of an index.
        project: ``pyproject.toml`` as the build had it, with the stamp.
        crates: The packages of ``Cargo.lock`` by name and version.
        places: The folders of the build.
    """

    tree: Mapping[str, bytes]
    version: str
    project: str
    crates: Mapping[tuple[str, str], dict[str, Any]]
    places: tuple[Place, ...]


def read_origin(
    commit: str,
    version: str | None,
    source_commit: str | None,
    checkout: str | None,
) -> Origin:
    """Read the commit and work out what the build made of it.

    Args:
        commit: The commit, in the repository of the current folder.
        version: The stamped version, or None for that of the commit.
        source_commit: The stamped address of the source, or None if there is none.
        checkout: The folder of the build, or None for the public runners.

    Returns:
        The origin of the packages.

    Raises:
        Refusal: If the commit lacks one of the files that the packages are derived from.
    """
    tree = read_tree(Path(), commit)
    if missing := {"pyproject.toml", "README.md", "Cargo.toml", "Cargo.lock"} - tree.keys():
        raise Refusal(f"the commit has no {sorted(missing)}")
    text = tree["pyproject.toml"].decode("utf-8")
    project = stamped_project(text, version, source_commit, "pyproject.toml")
    lock = tomllib.loads(tree["Cargo.lock"].decode("utf-8"))
    places = PUBLIC_RUNNERS
    if checkout is not None:
        folder = checkout.replace("\\", "/").rstrip("/")
        places = (Place(folder, f"{folder}/target/.cargo-home"),)
    return Origin(
        tree=tree,
        version=version or index_spelling(tomllib.loads(text)["project"]["version"]),
        project=project,
        crates={(p["name"], p["version"]): p for p in lock["package"]},
        places=places,
    )


# --- archives ---------------------------------------------------------------------------


def _is_safe(name: str) -> bool:
    parts = name.split("/")
    return not (set(parts) & {"", ".", ".."} or re.search(r"[\\:\x00-\x1f\x7f]", name))


def _local_header(entry: zipfile.ZipInfo, name: bytes) -> bytes:
    """Build the header in front of an entry from what the directory says about it."""
    year, month, day, hour, minute, second = entry.date_time
    return (
        struct.pack(
            "<4s5H3I2H",
            b"PK\3\4",
            entry.extract_version,
            entry.flag_bits,
            entry.compress_type,
            hour << 11 | minute << 5 | second // 2,
            (year - 1980) << 9 | month << 5 | day,
            entry.CRC,
            entry.compress_size,
            entry.file_size,
            len(name),
            0,
        )
        + name
    )


def _zip_entries(path: Path) -> Iterator[tuple[str, bytes | None]]:
    """Give name and content of each entry; the content is None if it is no regular file.

    The entries follow each other from the first byte to the directory, and the directory fills the
    rest. ``zipfile`` reads over anything that stands between them.
    """
    raw = path.read_bytes()
    place = names = 0
    with zipfile.ZipFile(io.BytesIO(raw)) as packed:
        entries = packed.infolist()
        if packed.comment or any(entry.comment or entry.extra for entry in entries):
            raise Refusal("the archive has a comment or an additional field")
        for number, entry in enumerate(entries, 1):
            name = entry.orig_filename.encode("utf-8" if entry.flag_bits & 0x800 else "cp437")
            header = _local_header(entry, name)
            if entry.header_offset != place or not raw.startswith(header, place):
                raise Refusal(f"entry {number} has two different headers or a gap in front")
            body = raw[place + len(header) :][: entry.compress_size]
            unpack = zlib.decompressobj(-15)
            if entry.compress_type != zipfile.ZIP_STORED and (
                unpack.decompress(body) is None or unpack.unused_data or not unpack.eof
            ):
                raise Refusal(f"entry {number} has bytes behind its content")
            place += len(header) + entry.compress_size
            names += len(name)
            regular = stat.S_IFMT(entry.external_attr >> 16) in (0, stat.S_IFREG)
            yield entry.orig_filename, packed.read(entry) if regular else None
    # The directory repeats each name behind 46 bytes, and 22 bytes end the archive.
    if len(raw) != place + 46 * len(entries) + names + 22:
        raise Refusal("the archive has bytes behind its last entry")


def _tar_entries(path: Path) -> Iterator[tuple[str, bytes | None]]:
    """Give name and content of each entry; the content is None if it is no regular file.

    The whole file is unpacked first, because ``tarfile`` does not notice a cut behind the last entry
    and reads over what stands between the files or behind the end.
    """
    raw = path.read_bytes()
    unpack = zlib.decompressobj(31)
    whole = unpack.decompress(raw)
    if raw[3] or unpack.unused_data or not unpack.eof:
        raise Refusal("the packed file has a name, a comment, a second part or is cut")
    end = 0
    with tarfile.open(fileobj=io.BytesIO(whole)) as packed:
        for entry in packed:
            link = entry.isreg() and entry.linkname
            if entry.uname or entry.gname or entry.uid or entry.gid or entry.pax_headers or link:
                raise Refusal("an entry of the archive names a user or has additional fields")
            if whole[end : entry.offset].strip(b"\0"):
                raise Refusal("the archive has bytes between its entries")
            stream = packed.extractfile(entry) if entry.isreg() else None
            end = entry.offset_data + (entry.size if stream else 0)
            yield entry.name, None if stream is None else stream.read()
    if whole[end:].strip(b"\0"):
        raise Refusal("the archive has bytes behind its last entry")


def read_entries(path: Path) -> dict[str, bytes]:
    """Read a wheel or an sdist whose entries are regular files with one plain name each.

    Args:
        path: A ``.whl`` or ``.tar.gz`` file.

    Returns:
        The content by the name in the archive.

    Raises:
        Refusal: If the archive cannot be read, or an entry is a link, a folder, a second one of its
            name, or has a name that can leave the folder it is unpacked in.
    """
    files: dict[str, bytes] = {}
    try:
        entries = (_zip_entries if path.suffix == ".whl" else _tar_entries)(path)
        for number, (name, data) in enumerate(entries, 1):
            if not _is_safe(name):
                raise Refusal(f"entry {number} has no plain name of a file")
            if data is None:
                raise Refusal(f"entry {number} is no regular file")
            if name in files:
                raise Refusal(f"entry {number} has a name that is there twice")
            files[name] = data
    except (
        OSError,
        EOFError,
        ValueError,
        RuntimeError,
        tarfile.TarError,
        zlib.error,
        zipfile.BadZipFile,
    ) as exc:
        if isinstance(exc, Refusal):
            raise
        raise Refusal(f"the archive is not readable ({type(exc).__name__})") from None
    return files


# --- text that cannot be derived ----------------------------------------------------------


def _is_build_path(rest: str, origin: Origin) -> bool:
    """Whether ``rest`` starts with a path that the build leaves in its files."""
    for place in origin.places:
        if rest.startswith(place.cargo) and (found := _REGISTRY.match(rest, len(place.cargo))):
            return any(found[1] == f"{name}-{version}" for name, version in origin.crates)
        if rest.startswith(place.checkout) and _OWN_FOLDER.match(rest, len(place.checkout)):
            return True
    return False


def find_private(
    text: str,
    origin: Origin,
    hosts: frozenset[str] | None = HOSTS,
) -> Iterator[tuple[int, str]]:
    """Find what tells about a machine or a network, without a list of its names.

    Args:
        text: The text, with one character per byte.
        origin: Knows the folders of the build.
        hosts: The servers an address may name, or None for any.

    Yields:
        Place and kind of each finding, never its text.
    """
    text = text.replace("\\", "/")
    for found in _PRIVATE_PATH.finditer(text):
        if not _is_build_path(text[found.start() : found.start() + 400], origin):
            yield found.start(), "a path of a home or build folder"
    for found in _ADDRESS.finditer(text):
        if "@" in found[1] or (hosts is not None and found[1].lower() not in hosts):
            yield found.start(), "an address of a server that is not listed"
    for found in _IP.finditer(text):
        yield found.start(), "an IP address"
    for found in _PRIVATE_NAME.finditer(text):
        yield found.start(), "a name of a private network"


def check_compiled(data: bytes, origin: Origin) -> Iterator[str]:
    """Search the compiled part, in text of one byte and of two bytes per character."""
    if not data:
        yield "is empty"
    for place, kind in find_private(data.decode("latin-1"), origin):
        yield f"{kind} at byte {place}"
    for wide in _WIDE.finditer(data):
        for place, kind in find_private(wide[0].decode("utf-16-le"), origin):
            yield f"{kind} at byte {wide.start() + 2 * place}"


# --- generated files ------------------------------------------------------------------------


def _people(entries: Iterable[Mapping[str, str]]) -> str:
    return ", ".join(email.utils.formataddr((e["name"], e["email"])) for e in entries)


def expected_metadata(origin: Origin) -> tuple[list[str], bytes]:
    """Work out the headers and the description that maturin writes for the project.

    Args:
        origin: The project file with the stamp, and the version.

    Returns:
        The header lines in sorted order, and the text after them.

    Raises:
        Refusal: If ``[project]`` has a key that is not known here.
    """
    project = tomllib.loads(origin.project)["project"]
    if unknown := project.keys() - PROJECT_KEYS:
        raise Refusal(f"[project] has keys without a check: {sorted(unknown)}")
    extras = project.get("optional-dependencies", {})
    lines = [
        "Metadata-Version: 2.4",
        f"Name: {project['name']}",
        f"Version: {origin.version}",
        f"Summary: {project['description']}",
        f"Keywords: {','.join(project['keywords'])}",
        f"Author-email: {_people(project['authors'])}",
        f"Maintainer-email: {_people(project['maintainers'])}",
        f"License-Expression: {project['license']}",
        f"Requires-Python: {project['requires-python']}",
        "Description-Content-Type: text/markdown; charset=UTF-8; variant=GFM",
        *(f"Classifier: {value}" for value in project["classifiers"]),
        *(f"Requires-Dist: {value}" for value in project["dependencies"]),
        *(f"Requires-Dist: {v} ; extra == '{extra}'" for extra in extras for v in extras[extra]),
        *(f"Provides-Extra: {extra}" for extra in extras),
        *(f"License-File: {value}" for value in project["license-files"]),
        *(f"Project-URL: {label}, {url}" for label, url in project["urls"].items()),
    ]
    return sorted(lines), origin.tree[project["readme"]] + b"\n"


def check_metadata(data: bytes, origin: Origin) -> Iterator[str]:
    """Compare ``METADATA`` or ``PKG-INFO`` with what the project gives; the order does not count."""
    head, _, body = data.partition(b"\n\n")
    lines, description = expected_metadata(origin)
    found = Counter(head.decode("utf-8", "replace").split("\n"))
    names = {line.partition(":")[0] for line in lines}
    for line in found - Counter(lines):
        name = line.partition(":")[0]
        yield f"header {name} differs" if name in names else "an unknown header"
    for line in Counter(lines) - found:
        yield f"header {line.partition(':')[0]} is missing or differs"
    if body != description:
        yield "the description is not README.md"


def check_wheel_file(data: bytes, tags: tuple[str, str, str]) -> Iterator[str]:
    """Check the keys and values of ``WHEEL`` against the tags in the name of the wheel."""
    python, abi, platforms = tags
    fixed = ["Wheel-Version: 1.0", "Root-Is-Purelib: false"]
    fixed += [f"Tag: {python}-{abi}-{platform}" for platform in platforms.split(".")]
    lines = [line for line in data.decode("utf-8", "replace").split("\n") if line]
    generator = [line for line in lines if line.startswith("Generator: ")]
    if sorted(set(lines) - set(generator)) != sorted(fixed) or len(lines) != len(fixed) + 1:
        yield "keys or values are not the known ones"
    if len(generator) != 1 or not _GENERATOR.fullmatch(generator[0].removeprefix("Generator: ")):
        yield "the generator is not a version of maturin"


def check_record(files: Mapping[str, bytes], record: str) -> Iterator[str]:
    """Compute ``RECORD`` again from the files of the wheel."""
    expected = {(record, "", "")}
    for name, data in files.items():
        if name != record:
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            expected.add((name, f"sha256={digest}", str(len(data))))
    text = io.StringIO(files[record].decode("utf-8", "replace"))
    try:
        rows = [tuple(row) for row in csv.reader(text)]
    except csv.Error:
        rows = []
    if len(rows) != len(expected) or set(rows) != expected:
        yield "is not the list of the files with their SHA-256 and size"


def check_lock(data: bytes, origin: Origin) -> Iterator[str]:
    """Check that ``Cargo.lock`` of the sdist is that of the commit without some whole packages."""
    head, *packages = data.decode("utf-8", "replace").split(_PACKAGE_START)
    known_head, *known = origin.tree["Cargo.lock"].decode("utf-8").split(_PACKAGE_START)
    # The last package of a file has no empty line behind it.
    rest = iter([package.rstrip("\n") for package in known])
    if head != known_head or not all(package.rstrip("\n") in rest for package in packages):
        yield "holds more than packages of Cargo.lock in the commit"


# --- list of components ------------------------------------------------------------------------


class _Sbom:
    """The check of one list of components, which collects what it cannot explain.

    Attributes:
        origin (Origin): What the build was made from.
        problems (list[str]): The findings, by field.
        refs (set[str]): The identifiers that a crate of the lock file can have.
    """

    def __init__(self, origin: Origin) -> None:
        """Prepare the identifiers of all crates, with each folder that the build can have."""
        self.origin = origin
        self.problems: list[str] = []
        self.refs = {ref for crate in origin.crates for ref in self._refs(*crate)}

    def _refs(self, name: str, version: str) -> set[str]:
        if "source" in self.origin.crates[name, version]:
            return {f"registry+{_CRATES_IO}#{name}@{version}"}
        roots = (place.checkout for place in self.origin.places)
        return {
            f"path+file://{'' if root.startswith('/') else '/'}{root}/crates/{name}#{version}"
            for root in roots
        }

    def need(self, holds: bool, field: str) -> None:
        """Note ``field`` as a problem unless ``holds``."""
        if not holds:
            self.problems.append(f"{field} is not explained")

    def keys(self, node: Mapping[str, Any], allowed: str, field: str) -> None:
        """Refuse a key that is not in the list ``allowed``."""
        self.need(node.keys() <= set(allowed.split()), f"a key of {field}")

    def searched(self, text: str, field: str) -> None:
        """Search a text that is not in the commit."""
        for _, kind in find_private(text, self.origin, hosts=None):
            self.problems.append(f"{kind} in {field}")

    def document(self, sbom: Mapping[str, Any]) -> None:
        """Check the whole list."""
        self.keys(
            sbom,
            "bomFormat specVersion version serialNumber metadata components dependencies",
            "the list",
        )
        fixed = (sbom["bomFormat"], sbom["specVersion"], sbom["version"])
        self.need(fixed == ("CycloneDX", "1.5", 1), "the format")
        # A build with SOURCE_DATE_EPOCH has no serial number.
        if "serialNumber" in sbom:
            self.need(bool(_SERIAL.fullmatch(sbom["serialNumber"])), "the serial number")
        self.metadata(sbom["metadata"])
        self.need(bool(sbom["components"]), "a list without crates")
        for component in sbom["components"]:
            self.component(component)
        for entry in sbom["dependencies"]:
            self.keys(entry, "ref dependsOn", "dependencies")
            refs = {entry["ref"], *entry.get("dependsOn", [])}
            self.need(refs <= self.refs, "a reference in dependencies")

    def metadata(self, node: Mapping[str, Any]) -> None:
        """Check the tool, the time, the authors and the crate that the list is about."""
        self.keys(node, "timestamp tools authors component properties", "metadata")
        time = r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d+Z"
        self.need(bool(re.fullmatch(time, node["timestamp"])), "the time")
        (tool,) = node["tools"]
        self.need(
            bool(re.fullmatch(r"\d+\.\d+\.\d+", tool.pop("version"))),
            "the version of the tool",
        )
        self.need(tool == {"vendor": "CycloneDX", "name": "cargo-cyclonedx"}, "the tool")
        authors = tomllib.loads(self.origin.project)["project"]["authors"]
        self.need(all(author in authors for author in node["authors"]), "an author")
        known = [{"name": "cdx:rustc:sbom:target:all_targets", "value": "true"}]
        self.need(node["properties"] == known, "a property")
        root = dict(node["component"])
        (target,) = root.pop("components")
        self.need(root["name"] == PACKAGE.replace("_", "-"), "the main crate")
        self.component(root)
        self.target(target, root)

    def target(self, node: Mapping[str, Any], root: Mapping[str, Any]) -> None:
        """Check the library of the main crate, which repeats what is said about the crate."""
        expected = {
            "type": "library",
            "bom-ref": f"{root['bom-ref']} bin-target-0",
            "name": PACKAGE,
            "version": root["version"],
            "purl": f"{root['purl']}#src/lib.rs",
        }
        found = {key: value for key, value in node.items() if key != "licenses"}
        self.need(found == expected, "the library of the main crate")
        self.licences(node.get("licenses", []))

    def licences(self, entries: Iterable[Mapping[str, Any]]) -> None:
        """Check that a licence is an SPDX expression and no other text."""
        for entry in entries:
            self.keys(entry, "expression", "a licence")
            words = entry["expression"].replace("(", "( ").replace(")", " )").split()
            joined = words[1::2] if "(" not in words else [w for w in words if w in {"AND", "OR"}]
            spdx = all(_LICENCE.fullmatch(word) for word in words)
            self.need(spdx and set(joined) <= {"AND", "OR", "WITH"}, "a licence")

    def component(self, node: Mapping[str, Any]) -> None:
        """Check one crate against ``Cargo.lock``, and an own one against its ``Cargo.toml``."""
        allowed = "type bom-ref author name version description scope licenses purl hashes"
        self.keys(node, f"{allowed} externalReferences", "a crate")
        name, version = node["name"], node["version"]
        crate = self.origin.crates.get((name, version))
        if crate is None:
            self.need(False, "a crate that is not in Cargo.lock")
            return
        self.need(node["type"] == "library", f"the type of {name}")
        self.need(node["scope"] in {"required", "excluded"}, f"the scope of {name}")
        self.need(node["bom-ref"] in self._refs(name, version), f"the identifier of {name}")
        self.licences(node.get("licenses", []))
        checksum = crate.get("checksum")
        hashes = [{"alg": "SHA-256", "content": checksum}] if checksum else []
        self.need(node.get("hashes", []) == hashes, f"the checksum of {name}")
        purl = f"pkg:cargo/{name}@{version}"
        urls = node.get("externalReferences", [])
        for entry in urls:
            self.keys(entry, "type url", "an address")
        texts = [node.get("author", ""), node.get("description", "")]
        if "source" in crate:
            self.need(node["purl"] == purl, f"the purl of {name}")
            self._foreign(name, texts, urls)
        else:
            path = "." if name == PACKAGE.replace("_", "-") else f"../{name}"
            found = re.sub(r"(?i)\\|%5C", "/", node["purl"])
            self.need(found == f"{purl}?download_url=file://{path}", f"the purl of {name}")
            self._own(name, [*texts, *(entry["url"] for entry in urls)])

    def _foreign(self, name: str, texts: list[str], urls: list[Mapping[str, str]]) -> None:
        for text in texts:
            self.searched(text, f"the text of {name}")
        for entry in urls:
            # Of the type "other" is the name of the C library that a crate binds to.
            form = r"[\w-]+" if entry["type"] == "other" else r"https?://\S+"
            self.need(bool(re.fullmatch(form, entry["url"])), f"an address of {name}")
            self.searched(entry["url"], f"an address of {name}")

    def _own(self, name: str, texts: list[str]) -> None:
        manifests = [
            self.origin.tree.get(path) for path in ("Cargo.toml", f"crates/{name}/Cargo.toml")
        ]
        values = {
            value for data in manifests if data for value in _strings(tomllib.loads(data.decode()))
        }
        self.need(all(not text or text in values for text in texts), f"a text of {name}")


def _strings(node: object) -> Iterator[str]:
    """Give every text of a TOML document, and a list of texts joined as the SBOM joins authors."""
    match node:
        case str():
            yield node
        case dict():
            for value in node.values():
                yield from _strings(value)
        case list():
            if all(isinstance(value, str) for value in node):
                yield ", ".join(map(str, node))
            for value in node:
                yield from _strings(value)


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    if len(dict(pairs)) != len(pairs):
        raise ValueError("a key is there twice")
    return dict(pairs)


def check_sbom(data: bytes, origin: Origin) -> Iterator[str]:
    """Check the list of components field by field; one of another form is refused as a whole."""
    check = _Sbom(origin)
    try:
        check.document(json.loads(data, object_pairs_hook=_object))
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError) as exc:
        yield f"has not the known form ({type(exc).__name__})"
    yield from check.problems


# --- packages -------------------------------------------------------------------------------------


def _copied(files: Mapping[str, bytes], origins: Mapping[str, bytes]) -> Iterator[str]:
    """Compare files with those of the commit under the name they have to have, if they have one."""
    for name, data in files.items():
        if name in origins and origins[name] != data:
            yield f"{name}: differs from the commit"


def _unknown(files: Iterable[str], known: Iterable[str]) -> Iterator[str]:
    """Refuse every name that is not in ``known``, without showing it."""
    for number, name in enumerate(files, 1):
        if name not in known:
            yield f"entry {number} is not in the commit"


def packed_sources(origin: Origin) -> set[str]:
    """List the files of the commit that an sdist has to have.

    maturin packs the Python package, the main crate and every own crate that one of them depends on.
    The optional ones are counted too, because ``include`` in the project file adds them: cargo reads
    their manifests. So ``include`` has to cover the whole folder of such a crate. Development dependencies are not followed.

    Args:
        origin: The commit.

    Returns:
        The paths, without the two files that maturin writes.
    """
    project = tomllib.loads(origin.project)["project"]
    folders, waiting = {f"python/{PACKAGE}/"}, [PACKAGE.replace("_", "-")]
    while waiting:
        folder = f"crates/{waiting.pop()}/"
        if folder not in folders and f"{folder}Cargo.toml" in origin.tree:
            folders.add(folder)
            manifest = tomllib.loads(origin.tree[f"{folder}Cargo.toml"].decode("utf-8"))
            for part in (manifest, *manifest.get("target", {}).values()):
                waiting += [*part.get("dependencies", {}), *part.get("build-dependencies", {})]
    named = {"Cargo.toml", "pyproject.toml", project["readme"], *project["license-files"]}
    return named | {path for path in origin.tree if path.startswith(tuple(folders))}


def check_wheel(files: Mapping[str, bytes], name: str, origin: Origin) -> Iterator[str]:
    """Explain every file of a wheel.

    Args:
        files: The content by name.
        name: The name of the wheel, which holds the version and the tags.
        origin: What it was built from.

    Yields:
        One line for each file that is not explained.
    """
    parts = _WHEEL_NAME.fullmatch(name)
    if parts is None or parts[1] != origin.version:
        yield f"the name is not that of a wheel of {origin.version}"
        return
    info = f"{PACKAGE}-{origin.version}.dist-info"
    licences = tomllib.loads(origin.project)["project"]["license-files"]
    copied = {f"{info}/licenses/{path}": origin.tree[path] for path in licences}
    copied |= {
        path.removeprefix("python/"): data
        for path, data in origin.tree.items()
        if path.startswith(f"python/{PACKAGE}/")
    }
    generated = {
        f"{info}/METADATA": lambda data: check_metadata(data, origin),
        f"{info}/WHEEL": lambda data: check_wheel_file(data, (parts[2], parts[3], parts[4])),
        f"{info}/RECORD": lambda _: check_record(files, f"{info}/RECORD"),
        f"{info}/sboms/spectrafit-core.cyclonedx.json": lambda data: check_sbom(data, origin),
    }
    compiled = [path for path in files if _COMPILED.fullmatch(path)]
    if len(compiled) != 1:
        yield f"has {len(compiled)} compiled files, not 1"
    for path in compiled:
        yield from (f"{path}: {problem}" for problem in check_compiled(files[path], origin))
    for path, check in generated.items():
        if path in files:
            yield from (f"{path}: {problem}" for problem in check(files[path]))
    yield from (f"{path}: is missing" for path in (generated.keys() | copied.keys()) - files.keys())
    yield from _copied(files, copied)
    yield from _unknown(files, {*generated, *compiled, *copied})


def check_sdist(files: Mapping[str, bytes], name: str, origin: Origin) -> Iterator[str]:
    """Explain every file of an sdist.

    Args:
        files: The content by name.
        name: The name of the sdist, which holds the version.
        origin: What it was built from.

    Yields:
        One line for each file that is not explained.
    """
    root = f"{PACKAGE}-{origin.version}"
    if name != f"{root}.tar.gz" or any(not path.startswith(f"{root}/") for path in files):
        yield f"the name or the folder is not {root}"
        return
    inner = {path.removeprefix(f"{root}/"): data for path, data in files.items()}
    generated = {
        "PKG-INFO": lambda data: check_metadata(data, origin),
        "Cargo.lock": lambda data: check_lock(data, origin),
    }
    for path, check in generated.items():
        if path in inner:
            yield from (f"{path}: {problem}" for problem in check(inner[path]))
        else:
            yield f"{path}: is missing"
    copied = {**origin.tree, "pyproject.toml": origin.project.encode("utf-8")}
    yield from _copied({p: d for p, d in inner.items() if p not in generated}, copied)
    yield from _unknown(inner, copied.keys() | generated.keys())
    yield from (f"{path}: is missing" for path in sorted(packed_sources(origin) - inner.keys()))


def compare(directory: Path, origin: Origin) -> tuple[int, list[str]]:
    """Look at every file of a directory.

    Args:
        directory: The wheels and the sdist, and nothing else.
        origin: What they were built from.

    Returns:
        The number of packages, and a line for everything that is not explained.
    """
    problems: list[str] = []
    paths = sorted(directory.iterdir())
    for number, path in enumerate(paths, 1):
        if not _PACKAGE_NAME.fullmatch(path.name) or path.is_symlink():
            problems.append(f"file {number} is no wheel and no sdist of {PACKAGE}")
            continue
        check = check_wheel if path.suffix == ".whl" else check_sdist
        try:
            problems += [f"{path.name}: {p}" for p in check(read_entries(path), path.name, origin)]
        except Refusal as exc:
            problems.append(f"{path.name}: {exc}")
    if not paths:
        problems.append("there is no file to compare")
    return len(paths), problems


def main(argv: list[str] | None = None) -> int:
    """Compare the packages of a directory with a commit.

    Args:
        argv: Command line without the program name.

    Returns:
        0 if every file is explained, 1 if not.
    """
    parser = argparse.ArgumentParser(description="Compare the files of a build with its commit.")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--version", help="the stamped version; empty for that of the commit")
    parser.add_argument("--source-commit", help="the stamped address; empty for none")
    parser.add_argument("--checkout", help="folder of the build, if it is no public runner")
    args = parser.parse_args(argv)
    try:
        origin = read_origin(
            args.commit,
            args.version or None,
            args.source_commit or None,
            args.checkout or None,
        )
        count, problems = compare(args.directory, origin)
    except (Refusal, ExportError, OSError) as exc:
        problems, count = [str(exc)], 0
    for problem in problems:
        print(f"ERROR dist_compare: {problem}", file=sys.stderr)
    if problems:
        return 1
    print(f"dist_compare: {count} file(s) hold nothing but the commit and what is derived from it")
    return 0


if __name__ == "__main__":
    sys.exit(main())
