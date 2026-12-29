"""Every file of a wheel or an sdist comes from the released commit, or has a check of its own.

``scripts/dist_compare.py`` is run on a small repository and on packages made for it here, in the form
that maturin writes. Each test plants one thing that must not reach an index. No network is used.
"""

from __future__ import annotations

import base64
import csv
import gzip
import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from collections.abc import Callable
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import dist_compare as compare  # ty: ignore[unresolved-import]

VERSION = "0.2.0a1"
URL = "https://git.example/grp/core/-/commit/" + "a" * 40
CHECKOUT = "/builds/grp/core"
CARGO = f"{CHECKOUT}/target/.cargo-home/registry/src/index.crates.io-0123456789abcdef"
NAME = f"spectrafit_core-{VERSION}"
INFO = f"{NAME}.dist-info"
SBOM = f"{INFO}/sboms/spectrafit-core.cyclonedx.json"
BINARY = "spectrafit_core/_core.abi3.so"
Files = dict[str, bytes]
# Put together, so that the search for private paths does not find them in this file.
LINUX, MACOS, WINDOWS = "/ho" + "me", "/Us" + "ers", "C:" + "\\Users"
LOGIN = "ada:" + "pw@"

SOURCES = {
    "README.md": "# Title\n\nText with a colon: here\n",
    "LICENSE": "free\n",
    "python/spectrafit_core/__init__.py": "x = 1\n",
    "python/spectrafit_core/sub/a.py": "y = 2\n",
    "python/oracles/b.py": "z = 3\n",
    "crates/spectrafit-core/Cargo.toml": '[package]\nname = "spectrafit-core"\ndescription = "Core"\n',
    "crates/spectrafit-core/src/lib.rs": "fn f() {}\n",
    "Cargo.toml": '[workspace.package]\nversion = "0.2.0-alpha.1"\nauthors = ["Ada B. <ada@example.org>"]\n'
    'documentation = "https://docs.example/core"\n',
    "Cargo.lock": 'version = 4\n\n[[package]]\nname = "spectrafit-bench"\nversion = "0.2.0-alpha.1"\n\n'
    '[[package]]\nname = "spectrafit-core"\nversion = "0.2.0-alpha.1"\ndependencies = [\n "serde",\n]\n\n'
    '[[package]]\nname = "serde"\nversion = "1.0.1"\n'
    'source = "registry+https://github.com/rust-lang/crates.io-index"\nchecksum = "'
    + "c" * 64
    + '"\n',
    "pyproject.toml": """[project]
name = "spectrafit-core"
version = "0.2.0-alpha.1"
description = "Fits"
readme = "README.md"
license = "MIT"
license-files = ["LICENSE"]
authors = [{ name = "Ada B.", email = "ada@example.org" }]
maintainers = [{ name = "Ada B.", email = "ada@example.org" }]
keywords = ["a", "b"]
classifiers = ["Typing :: Typed"]
requires-python = ">=3.13"
dependencies = ["numpy>=2"]

[project.urls]
Homepage = "https://example.org"

[project.optional-dependencies]
jax = ["jax>=0.10"]

[tool.maturin]
python-source = "python"
python-packages = ["spectrafit_core"]
module-name = "spectrafit_core._core"
""",
}
METADATA = f"""Metadata-Version: 2.4
Name: spectrafit-core
Version: {VERSION}
Classifier: Typing :: Typed
Requires-Dist: numpy>=2
Requires-Dist: jax>=0.10 ; extra == 'jax'
Provides-Extra: jax
License-File: LICENSE
Summary: Fits
Keywords: a,b
Author-email: "Ada B." <ada@example.org>
Maintainer-email: "Ada B." <ada@example.org>
License-Expression: MIT
Requires-Python: >=3.13
Description-Content-Type: text/markdown; charset=UTF-8; variant=GFM
Project-URL: Homepage, https://example.org
Project-URL: Source-Commit, {URL}

{SOURCES["README.md"]}
"""
PROGRAM = (
    b"\x7fELF\0\x01"
    + f"{CARGO}/serde-1.0.1/src/lib.rs".encode()
    + b"src/x.rs\0see https://github.com/a/b\0version 1.2.3\0\xff\xfe"
)


def _component(name: str, version: str, checkout: str = CHECKOUT) -> dict:
    own = name.startswith("spectrafit")
    ref = (
        f"path+file://{checkout}/crates/{name}#{version}"
        if own
        else f"registry+https://github.com/rust-lang/crates.io-index#{name}@{version}"
    )
    path = "." if name == "spectrafit-core" else f"../{name}"
    entry = {
        "type": "library",
        "bom-ref": ref,
        "author": "Ada B. <ada@example.org>" if own else "Bo <bo@crates.example>",
        "name": name,
        "version": version,
        "description": "Core" if own else "Reads and writes",
        "scope": "required",
        "licenses": [{"expression": "MIT OR Apache-2.0"}],
        "purl": f"pkg:cargo/{name}@{version}" + (f"?download_url=file://{path}" if own else ""),
        "externalReferences": [
            {
                "type": "documentation",
                "url": "https://docs.example/core" if own else "https://serde.example",
            },
        ],
    }
    if not own:
        entry["hashes"] = [{"alg": "SHA-256", "content": "c" * 64}]
        entry["externalReferences"].append({"type": "other", "url": "python"})
    return entry


SERIAL = "urn:uuid:01234567-89ab-4cde-8f01-23456789abcd"


def _sbom(checkout: str = CHECKOUT) -> dict:
    core = _component("spectrafit-core", "0.2.0-alpha.1", checkout)
    serde = _component("serde", "1.0.1")
    target = {
        "type": "library",
        "bom-ref": core["bom-ref"] + " bin-target-0",
        "name": "spectrafit_core",
        "version": core["version"],
        "licenses": [{"expression": "MIT"}],
        "purl": core["purl"] + "#src/lib.rs",
    }
    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "version": 1,
        "metadata": {
            "timestamp": "2026-12-31T23:59:59.000000000Z",
            "tools": [{"vendor": "CycloneDX", "name": "cargo-cyclonedx", "version": "0.5.10"}],
            "authors": [{"name": "Ada B.", "email": "ada@example.org"}],
            "component": {**core, "components": [target]},
            "properties": [{"name": "cdx:rustc:sbom:target:all_targets", "value": "true"}],
        },
        "components": [serde],
        "dependencies": [
            {"ref": core["bom-ref"], "dependsOn": [serde["bom-ref"]]},
            {"ref": serde["bom-ref"]},
        ],
    }


def _record(files: Files) -> bytes:
    out = io.StringIO()
    rows = csv.writer(out, lineterminator="\n")
    for name, data in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        rows.writerow([name, f"sha256={digest}", len(data)])
    rows.writerow([f"{INFO}/RECORD", "", ""])
    return out.getvalue().encode()


def _wheel_files() -> Files:
    return {
        "spectrafit_core/__init__.py": b"x = 1\n",
        "spectrafit_core/sub/a.py": b"y = 2\n",
        BINARY: PROGRAM,
        f"{INFO}/METADATA": METADATA.encode(),
        f"{INFO}/WHEEL": b"Wheel-Version: 1.0\nGenerator: maturin (1.17.0)\nRoot-Is-Purelib: false\n"
        b"Tag: cp313-abi3-manylinux_2_28_x86_64\n",
        f"{INFO}/licenses/LICENSE": b"free\n",
        SBOM: json.dumps(_sbom()).encode(),
    }


def _stamped() -> str:
    text = SOURCES["pyproject.toml"]
    return text.replace("[project.urls]\n", f'[project.urls]\nSource-Commit = "{URL}"\n')


def _sdist_files() -> Files:
    lock = SOURCES["Cargo.lock"]
    start, end = lock.index('[[package]]\nname = "spectrafit-bench'), lock.index("[[package]]", 30)
    return {
        "PKG-INFO": METADATA.encode(),
        "pyproject.toml": _stamped().encode(),
        "Cargo.lock": (lock[:start] + lock[end:]).encode(),
        **{
            name: SOURCES[name].encode()
            for name in (
                "README.md",
                "LICENSE",
                "Cargo.toml",
                "crates/spectrafit-core/Cargo.toml",
                "crates/spectrafit-core/src/lib.rs",
                "python/spectrafit_core/__init__.py",
                "python/spectrafit_core/sub/a.py",
            )
        },
    }


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "repo"
    for name, text in SOURCES.items():
        (path / name).parent.mkdir(parents=True, exist_ok=True)
        (path / name).write_bytes(text.encode())
    for command in (["init", "-q", "-b", "main"], ["add", "."], ["commit", "-q", "-m", "x"]):
        config = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
        config += ["-c", "commit.gpgsign=false", "-c", "core.autocrlf=false"]
        subprocess.run(["git", *config, *command], cwd=path, check=True)
    monkeypatch.chdir(path)
    return path


def _put_wheel(
    files: Files,
    *,
    record: bool = True,
    extra: Callable[[zipfile.ZipFile], None] | None = None,
    platform: str = "manylinux_2_28_x86_64",
) -> Path:
    dist = Path("dist")
    dist.mkdir(exist_ok=True)
    if record:
        files = {**files, f"{INFO}/RECORD": _record(files)}
    path = dist / f"{NAME}-cp313-abi3-{platform}.whl"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as packed:
        for name, data in files.items():
            packed.writestr(name, data)
        if extra:
            extra(packed)
    return dist


def _put_sdist(files: Files, *members: tarfile.TarInfo, root: str = NAME) -> Path:
    dist = Path("dist")
    dist.mkdir(exist_ok=True)
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(f"{root}/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        for member in members:
            tar.addfile(member)
    (dist / f"{NAME}.tar.gz").write_bytes(gzip.compress(raw.getvalue()))
    return dist


def _run(*options: str) -> int:
    args = ["dist", "--commit", "HEAD", "--source-commit", URL, "--checkout", CHECKOUT]
    return compare.main([*args, *options])


def _refused(capsys: pytest.CaptureFixture[str], *words: str, hidden: str = "\n\n") -> None:
    assert _run() == 1
    err = capsys.readouterr().err
    assert all(word in err for word in words), err
    assert hidden not in err


# --- what passes ----------------------------------------------------------------


def test_a_wheel_and_an_sdist_of_the_commit_pass(
    repo: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The working tree does not count: it is changed here, as a checkout on Windows changes it."""
    _put_wheel(_wheel_files())
    _put_sdist(_sdist_files())
    (repo / "python/spectrafit_core/__init__.py").write_bytes(b"x = 1\r\n")
    assert _run() == 0, capsys.readouterr().err
    assert "2 file(s)" in capsys.readouterr().out


def test_a_development_version_passes_with_its_number_only(repo: Path) -> None:
    """The stamped number stands in the name, the metadata and the project file of the sdist."""
    dev = "0.2.0a1.dev20261231235959"
    new = {
        name.replace(VERSION, dev): data.replace(
            f"Version: {VERSION}\n".encode(),
            f"Version: {dev}\n".encode(),
        )
        for name, data in _wheel_files().items()
    }
    record = _record(new).replace(
        f"{INFO}/RECORD".encode(),
        f"spectrafit_core-{dev}.dist-info/RECORD".encode(),
    )
    new[f"spectrafit_core-{dev}.dist-info/RECORD"] = record
    path = _put_wheel(new, record=False) / f"{NAME}-cp313-abi3-manylinux_2_28_x86_64.whl"
    path.rename(path.with_name(path.name.replace(VERSION, dev)))
    assert _run("--version", dev) == 0
    assert _run() == 1
    assert _run("--version", "0.2.0a2.dev20261231235959") == 1


@pytest.mark.parametrize(
    ("checkout", "cargo"),
    [
        (f"{LINUX}/runner/work/SpectraFit-Core/SpectraFit-Core", "/root/.cargo"),
        (f"{MACOS}/runner/work/SpectraFit-Core/SpectraFit-Core", f"{MACOS}/runner/.cargo"),
        ("D:\\a\\SpectraFit-Core\\SpectraFit-Core", f"{WINDOWS}\\runneradmin\\.cargo"),
    ],
)
def test_the_folders_of_the_public_runners_are_known(
    repo: Path,
    checkout: str,
    cargo: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Without ``--checkout`` the three systems of the release build pass, and no other folder."""
    files = _wheel_files()
    slash = "\\" if "\\" in checkout else "/"
    tail = "/registry/src/index.crates.io-0123456789abcdef/serde-1.0.1/src/lib.rs"
    files[BINARY] = (cargo + tail.replace("/", slash)).encode() + b"\0"
    url = checkout.replace("\\", "/")
    files[SBOM] = json.dumps(_sbom(url if url.startswith("/") else f"/{url}")).encode()
    _put_wheel(files)
    args = ["dist", "--commit", "HEAD", "--source-commit", URL]
    assert compare.main(args) == 0, capsys.readouterr().err
    assert _run() == 1


# --- files ----------------------------------------------------------------------


def _changed(name: str, data: bytes | None) -> Callable[[Files], None]:
    def change(files: Files) -> None:
        if data is None:
            del files[name]
        else:
            files[name] = data

    return change


@pytest.mark.parametrize(
    ("change", "word"),
    [
        (_changed("spectrafit_core/new.py", b"x = 1\n"), "is not in the commit"),
        (_changed("spectrafit_core/__init__.py", b"x = 2\n"), "spectrafit_core/__init__.py"),
        (_changed("spectrafit_core/__init__.py", b"x = 1\r\n"), "spectrafit_core/__init__.py"),
        (_changed("spectrafit_core/__init__.py", b""), "spectrafit_core/__init__.py"),
        (_changed("spectrafit_core/sub/a.py", None), "spectrafit_core/sub/a.py"),
        (_changed("oracles/b.py", b"z = 3\n"), "is not in the commit"),
        (_changed("README.md", SOURCES["README.md"].encode()), "is not in the commit"),
        (_changed(f"{INFO}/licenses/LICENSE", b"other\n"), "LICENSE"),
        (_changed(f"{INFO}/licenses/LICENSE", None), "LICENSE"),
        (
            _changed(f"{INFO}/licenses/README.md", SOURCES["README.md"].encode()),
            "is not in the commit",
        ),
        (_changed(f"{INFO}/entry_points.txt", b""), "is not in the commit"),
        (_changed("spectrafit_core/_other.abi3.so", PROGRAM), "is not in the commit"),
        (_changed("spectrafit_core/_core.pyd", PROGRAM), "compiled"),
        (_changed(BINARY, None), "compiled"),
        (_changed(BINARY, b""), "empty"),
        (_changed(SBOM, None), "cyclonedx"),
        (_changed(f"{INFO}/METADATA", None), "METADATA"),
    ],
)
def test_a_wheel_with_another_file_is_refused(
    repo: Path,
    change: Callable[[Files], None],
    word: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    files = _wheel_files()
    change(files)
    _put_wheel(files)
    _refused(capsys, word)


@pytest.mark.parametrize(
    ("change", "word"),
    [
        (_changed("notes.txt", b"x"), "entry 11 is not in the commit"),
        (_changed("README.md", b"# Other\n"), "README.md"),
        (_changed("Cargo.toml", SOURCES["Cargo.toml"].encode() + b"# x\n"), "Cargo.toml"),
        (_changed("crates/spectrafit-core/src/lib.rs", b"fn g() {}\n"), "lib.rs"),
        (_changed("pyproject.toml", SOURCES["pyproject.toml"].encode()), "pyproject.toml"),
        (_changed("pyproject.toml", _stamped().encode() + b"# x\n"), "pyproject.toml"),
        (_changed("PKG-INFO", None), "PKG-INFO"),
        (_changed("LICENSE", None), "LICENSE: is missing"),
        (_changed("README.md", None), "README.md: is missing"),
        (_changed("Cargo.toml", None), "Cargo.toml: is missing"),
        (_changed("pyproject.toml", None), "pyproject.toml: is missing"),
        (_changed("python/spectrafit_core/sub/a.py", None), "sub/a.py: is missing"),
        (_changed("crates/spectrafit-core/src/lib.rs", None), "lib.rs: is missing"),
        (_changed("PKG-INFO", METADATA.encode() + b"x"), "PKG-INFO"),
        (_changed("Cargo.lock", b"version = 3\n"), "Cargo.lock"),
        (
            _changed("Cargo.lock", SOURCES["Cargo.lock"].encode().replace(b"1.0.1", b"1.0.2")),
            "Cargo.lock",
        ),
        (
            _changed("Cargo.lock", SOURCES["Cargo.lock"].encode().replace(b"\n\n[", b"\n# x\n\n[")),
            "Cargo.lock",
        ),
    ],
)
def test_an_sdist_with_another_file_is_refused(
    repo: Path,
    change: Callable[[Files], None],
    word: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    files = _sdist_files()
    change(files)
    _put_sdist(files)
    _refused(capsys, word)


@pytest.mark.parametrize(
    "name",
    [
        "../x.py",
        "spectrafit_core/../x.py",
        "/etc/x",
        "a//b",
        "./x",
        "C:/x",
        "a\\b",
        "spectrafit_core/",
    ],
)
def test_a_name_that_leaves_the_folder_is_refused(
    repo: Path,
    name: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _put_wheel(_wheel_files(), extra=lambda packed: packed.writestr(zipfile.ZipInfo(name), b""))
    _refused(capsys, "name")


@pytest.mark.filterwarnings("ignore:Duplicate name")
def test_a_second_entry_of_a_name_is_refused(
    repo: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Also when both have the right content, because installers differ in which one they take."""
    name = "spectrafit_core/__init__.py"
    _put_wheel(_wheel_files(), extra=lambda packed: packed.writestr(name, b"x = 1\n"))
    _put_sdist(_sdist_files())
    _refused(capsys, "entry 9 ", "twice")


def test_a_link_in_a_wheel_is_refused(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    def link(packed: zipfile.ZipFile) -> None:
        info = zipfile.ZipInfo("spectrafit_core/link.py")
        info.external_attr = 0o120777 << 16
        packed.writestr(info, "__init__.py")

    _put_wheel(_wheel_files(), extra=link)
    _refused(capsys, "entry 9 is no regular file", hidden="link.py")


def test_a_comment_of_a_wheel_is_refused(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    def comment(packed: zipfile.ZipFile) -> None:
        packed.comment = b"built by ada"

    _put_wheel(_wheel_files(), extra=comment)
    _refused(capsys, "comment")


@pytest.mark.parametrize(
    "kind",
    [tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.DIRTYPE, tarfile.FIFOTYPE],
)
def test_a_link_in_an_sdist_is_refused(
    repo: Path,
    kind: bytes,
    capsys: pytest.CaptureFixture[str],
) -> None:
    member = tarfile.TarInfo(f"{NAME}/link")
    member.type, member.linkname = kind, "README.md"
    _put_sdist(_sdist_files(), member)
    _refused(capsys, "entry 11 is no regular file", hidden="link")


@pytest.mark.parametrize("name", ["on_bigbox.py", "../on_bigbox", "spectrafit_core/on_bigbox/"])
def test_the_name_of_a_refused_file_is_not_shown(
    repo: Path,
    name: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A name can tell as much as a text. The place in the archive is enough to find it."""
    _put_wheel(_wheel_files(), extra=lambda packed: packed.writestr(zipfile.ZipInfo(name), b""))
    _put_sdist({**_sdist_files(), name: b""})
    (Path("dist") / "on_bigbox.whl").write_text("x")
    _refused(capsys, "entry 9 ", "entry 11 ", "file 1", hidden="bigbox")


# --- what stands between the files ----------------------------------------------


def _edit(path: Path, change: Callable[[bytearray], object]) -> None:
    data = bytearray(path.read_bytes())
    change(data)
    path.write_bytes(data)


def _wheel_path() -> Path:
    return Path("dist") / f"{NAME}-cp313-abi3-manylinux_2_28_x86_64.whl"


def _insert(data: bytearray, place: int, more: bytes) -> None:
    """Put ``more`` in front of byte ``place`` and move the numbers of the directory along."""
    end = len(data) - 22
    start = int.from_bytes(data[end + 16 : end + 20], "little")
    entry = start
    while entry < end:
        offset = int.from_bytes(data[entry + 42 : entry + 46], "little")
        if offset >= place:
            data[entry + 42 : entry + 46] = (offset + len(more)).to_bytes(4, "little")
        entry += 46 + int.from_bytes(data[entry + 28 : entry + 30], "little")
    data[end + 16 : end + 20] = (start + len(more)).to_bytes(4, "little")
    data[place:place] = more


def _second_entry(data: bytearray) -> int:
    return data.index(b"PK\x03\x04", 4)


@pytest.mark.parametrize(
    "change",
    [
        lambda data: data.__setitem__(slice(0, 0), b"hidden"),
        lambda data: _insert(data, 0, b"hidden"),
        lambda data: _insert(data, _second_entry(data), b"hidden"),
        lambda data: _insert(data, data.index(b"PK\x01\x02"), b"hidden"),
        lambda data: data.extend(b"hidden"),
        lambda data: data.__setitem__(slice(10, 12), b"\1\1"),
        lambda data: data.__setitem__(30, ord("t")),
    ],
    ids=["in front", "first", "gap", "before the directory", "behind", "time", "name"],
)
def test_bytes_outside_the_files_of_a_wheel_are_refused(
    repo: Path,
    change: Callable[[bytearray], object],
    capsys: pytest.CaptureFixture[str],
) -> None:
    _put_wheel(_wheel_files())
    _edit(_wheel_path(), change)
    _refused(capsys, "dist_compare:")


@pytest.mark.parametrize("side", ["local", "central", "both"])
def test_an_additional_field_of_a_wheel_is_refused(
    repo: Path,
    side: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Such a field can hold any text, and the two headers of an entry have one each."""
    field = b"\xfe\xca\x03\x00ada"

    def add(packed: zipfile.ZipFile) -> None:
        info = zipfile.ZipInfo("spectrafit_core/__init__.py")
        if side != "central":
            info.extra = field
        packed.writestr(info, b"x = 1\n")
        info.extra = b"" if side == "local" else field

    files = _wheel_files()
    record = {f"{INFO}/RECORD": _record(files)}
    del files["spectrafit_core/__init__.py"]
    _put_wheel({**files, **record}, record=False, extra=add)
    _refused(capsys, "additional" if side != "local" else "headers")


def test_bytes_behind_the_packed_content_are_refused(
    repo: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The size of an entry can be more than what is needed to unpack it."""
    _put_wheel(_wheel_files())

    def change(data: bytearray) -> None:
        end = _second_entry(data)
        size = int.from_bytes(data[18:22], "little") + 6
        entry = data.index(b"PK\x01\x02")
        data[18:22] = data[entry + 20 : entry + 24] = size.to_bytes(4, "little")
        _insert(data, end, b"hidden")

    _edit(_wheel_path(), change)
    _refused(capsys, "entry 1 ")


def test_the_directory_cannot_point_past_the_content_of_an_entry(
    repo: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The right content stands inside of the compiled part, and another one in its own place."""
    name = "spectrafit_core/__init__.py"
    info = zipfile.ZipInfo(name)
    alone = io.BytesIO()
    with zipfile.ZipFile(alone, "w") as packed:
        packed.writestr(info, b"x = 1\n")
    entry = alone.getvalue()[: 30 + len(name) + 6]
    files = _wheel_files()
    files[BINARY] += entry
    data = {**files, f"{INFO}/RECORD": _record(files)}
    path = _put_wheel({}, record=False) / _wheel_path().name
    with zipfile.ZipFile(path, "w") as packed:
        for key, content in data.items():
            packed.writestr(info if key == name else key, content)
    assert _run() == 0, capsys.readouterr().err

    def change(raw: bytearray) -> None:
        directory = raw.index(b"PK\x01\x02")
        raw[directory + 42 : directory + 46] = raw.index(entry, 1).to_bytes(4, "little")
        raw[len(entry) - 6 : len(entry)] = b"HIDDEN"

    _edit(path, change)
    _refused(capsys, "entry 1 ")


def _tar(files: Files) -> bytes:
    return gzip.decompress((_put_sdist(files) / f"{NAME}.tar.gz").read_bytes())


@pytest.mark.parametrize(
    "change",
    [
        lambda raw: gzip.compress(raw) + gzip.compress(b"hidden"),
        lambda raw: gzip.compress(raw) + b"hidden",
        lambda raw: gzip.compress(raw + b"hidden"),
        lambda raw: gzip.compress(raw[:600] + b"hidden" + raw[606:]),
        lambda raw: gzip.compress(raw)[:-9],
        lambda raw: (
            b"\x1f\x8b\x08\x08" + gzip.compress(raw)[4:10] + b"a\0" + gzip.compress(raw)[10:]
        ),
        lambda raw: (
            b"\x1f\x8b\x08\x10" + gzip.compress(raw)[4:10] + b"a\0" + gzip.compress(raw)[10:]
        ),
    ],
    ids=["second member", "behind", "behind the tar", "padding", "cut", "name", "comment"],
)
def test_bytes_outside_the_files_of_an_sdist_are_refused(
    repo: Path,
    change: Callable[[bytes], bytes],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The first file has a few bytes only, so byte 600 of the tar stands behind its content."""
    raw = _tar({"LICENSE": b"free\n", **_sdist_files()})
    path = Path("dist") / f"{NAME}.tar.gz"
    path.write_bytes(gzip.compress(raw))
    assert _run() == 0, capsys.readouterr().err
    path.write_bytes(change(raw))
    _refused(capsys, "dist_compare:")


def test_an_sdist_needs_the_crates_that_the_main_one_depends_on(
    repo: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An optional dependency too, and what it depends on; not a crate that nothing here names."""
    crates = {
        "crates/spectrafit-core/Cargo.toml": '[package]\nname = "spectrafit-core"\n'
        "[dependencies]\nspectrafit-a = { workspace = true, optional = true }\n",
        "crates/spectrafit-a/Cargo.toml": "[target.'cfg(unix)'.dependencies]\nspectrafit-b.workspace = true\n"
        "[dev-dependencies]\nspectrafit-c.workspace = true\n",
        "crates/spectrafit-b/Cargo.toml": '[package]\nname = "spectrafit-b"\n',
        "crates/spectrafit-c/Cargo.toml": '[package]\nname = "spectrafit-c"\n',
    }
    for name, text in crates.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text)
    for command in (["add", "crates"], ["commit", "-q", "-m", "x"]):
        config = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
        subprocess.run(["git", *config, "-c", "commit.gpgsign=false", *command], check=True)
    files = _sdist_files() | {name: text.encode() for name, text in crates.items()}
    del files["crates/spectrafit-c/Cargo.toml"]
    _put_sdist(files)
    assert _run() == 0, capsys.readouterr().err
    for name in ("a", "b"):
        path = f"crates/spectrafit-{name}/Cargo.toml"
        _put_sdist({key: data for key, data in files.items() if key != path})
        _refused(capsys, f"{path}: is missing")


@pytest.mark.parametrize(
    ("order", "passes"),
    [([0, 1, 2], True), ([1, 2], True), ([1], True), ([2, 1], False), ([1, 1, 2], False)],
)
def test_the_packages_of_the_lock_file_keep_their_order(
    repo: Path,
    order: list[int],
    passes: bool,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """maturin leaves out whole packages; it neither moves nor repeats one."""
    head, *packages = SOURCES["Cargo.lock"].split("[[package]]\n")
    chosen = [packages[i].rstrip("\n") + "\n" for i in order]
    lock = head + "\n".join(f"[[package]]\n{text}" for text in chosen)
    _put_sdist({**_sdist_files(), "Cargo.lock": lock.encode()})
    assert (_run() == 0) is passes, capsys.readouterr().err


@pytest.mark.parametrize("field", ["uname", "gname", "linkname"])
def test_the_user_of_the_build_in_an_sdist_is_refused(
    repo: Path,
    field: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    member = tarfile.TarInfo(f"{NAME}/LICENSE.txt")
    setattr(member, field, "ada")
    _put_sdist(_sdist_files(), member)
    _refused(capsys, "names a user")


def test_an_sdist_has_one_folder(repo: Path) -> None:
    _put_sdist(_sdist_files(), root="other-1")
    assert _run() == 1


def test_an_unreadable_or_other_file_is_refused(
    repo: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dist = Path("dist")
    dist.mkdir()
    assert _run() == 1
    (dist / "notes.txt").write_text("x")
    _refused(capsys, "file 1", "no wheel", hidden="notes.txt")
    (dist / "notes.txt").unlink()
    (dist / f"{NAME}-cp313-abi3-win_amd64.whl").write_text("x")
    _refused(capsys, "not readable")


# --- generated files --------------------------------------------------------------


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("Summary: Fits\n", "Summary: Fits\nX-Built-By: ada\n"),
        ("Summary: Fits\n", ""),
        ("Summary: Fits\n", "Summary: Fits\nSummary: Fits\n"),
        ("Summary: Fits\n", "Summary: Other\n"),
        ("Summary: Fits\n", "Summary: Fits\n  and more\n"),
        (URL, URL[:-1] + "b"),
        ("Text with", "Text without"),
        ("numpy>=2\n", "numpy>=3\n"),
    ],
)
def test_the_metadata_is_what_the_project_file_says(
    repo: Path,
    old: str,
    new: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    files = _wheel_files()
    files[f"{INFO}/METADATA"] = METADATA.replace(old, new, 1).encode()
    _put_wheel(files)
    _refused(capsys, "METADATA")


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (b"Tag:", b"Built-By: ada\nTag:"),
        (b"manylinux_2_28_x86_64", b"win_amd64"),
        (b"maturin (1.17.0)", b"maturin on bigbox"),
        (b"false", b"true"),
    ],
)
def test_the_wheel_file_has_known_keys_only(
    repo: Path,
    old: bytes,
    new: bytes,
    capsys: pytest.CaptureFixture[str],
) -> None:
    files = _wheel_files()
    files[f"{INFO}/WHEEL"] = files[f"{INFO}/WHEEL"].replace(old, new)
    _put_wheel(files)
    _refused(capsys, "WHEEL")


@pytest.mark.parametrize("change", ["missing", "more", "digest", "size", "twice", "itself"])
def test_the_record_is_recomputed(
    repo: Path,
    change: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    files = _wheel_files()
    lines = _record(files).decode().splitlines(keepends=True)
    match change:
        case "missing":
            del lines[0]
        case "more":
            lines.insert(0, "a.py,sha256=x,1\n")
        case "digest":
            lines[0] = re.sub(r"sha256=.", "sha256=_", lines[0])
        case "size":
            lines[0] = lines[0].replace(",6\n", ",7\n")
        case "twice":
            lines.append(lines[0])
        case "itself":
            del lines[-1]
    files[f"{INFO}/RECORD"] = "".join(lines).encode()
    _put_wheel(files, record=False)
    _refused(capsys, "RECORD")


@pytest.mark.parametrize(
    ("name", "data"),
    [
        (f"{INFO}/RECORD", b"a" * 200_000 + b",x,1\n"),
        (SBOM, b'{"components": ' + b"[" * 200_000 + b"]" * 200_000 + b"}"),
    ],
    ids=["a field that is too long", "a list that is too deep"],
)
def test_a_file_that_cannot_be_read_ends_in_one_sentence(
    repo: Path,
    name: str,
    data: bytes,
    capsys: pytest.CaptureFixture[str],
) -> None:
    files = {**_wheel_files(), name: data}
    if name == SBOM:
        files[f"{INFO}/RECORD"] = _record(files)
    _put_wheel(files, record=False)
    assert _run() == 1
    err = capsys.readouterr().err
    assert err.count("\n") == 1, err
    assert f"{name}: " in err


def _set(value: object, *path: str | int) -> Callable[[dict], None]:
    def change(sbom: dict) -> None:
        node = sbom
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value

    return change


@pytest.mark.parametrize(
    "change",
    [
        _set([], "components"),
        _set(f"file://{LINUX}/ada/core", "components", 0, "description"),
        _set(
            f"path+file://{LINUX}/ada/core/crates/spectrafit-core#0.2.0-alpha.1",
            "components",
            0,
            "bom-ref",
        ),
        _set(f"path+file://{LINUX}/ada/core", "metadata", "component", "bom-ref"),
        _set(f"pkg:cargo/serde@1.0.1?download_url=file://{LINUX}/ada", "components", 0, "purl"),
        _set(f"path+file://{LINUX}/ada/core", "dependencies", 0, "dependsOn", 0),
        _set(f"path+file://{LINUX}/ada/core", "dependencies", 1, "ref"),
        _set("http://10.1.2.3/x", "components", 0, "externalReferences", 0, "url"),
        _set("https://git.corp.internal/x", "components", 0, "externalReferences", 0, "url"),
        _set(f"https://{LOGIN}serde.example/x", "components", 0, "externalReferences", 0, "url"),
        _set("file:///x", "components", 0, "externalReferences", 0, "url"),
        _set("https://other.example", "metadata", "component", "externalReferences", 0, "url"),
        _set("Eve <eve@example.org>", "metadata", "component", "author"),
        _set("Eve", "metadata", "authors", 0, "name"),
        _set("Secret plan", "metadata", "component", "description"),
        _set("tokio", "components", 0, "name"),
        _set("1.0.2", "components", 0, "version"),
        _set("d" * 64, "components", 0, "hashes", 0, "content"),
        _set([], "components", 0, "hashes"),
        _set("ask ada", "components", 0, "licenses", 0, "expression"),
        _set("x", "components", 0, "comment"),
        _set("x", "metadata", "lifecycles"),
        _set("x", "serialNumber"),
        _set("", "serialNumber"),
        _set(None, "serialNumber"),
        _set(SERIAL.removeprefix("urn:uuid:"), "serialNumber"),
        _set(f"{SERIAL} ada", "serialNumber"),
        _set(f"{SERIAL}\n", "serialNumber"),
        _set(SERIAL.upper(), "serialNumber"),
        _set("urn:uuid:01234567-89ab-1cde-8f01-23456789abcd", "serialNumber"),
        _set("x", "annotations"),
        _set("bigbox", "metadata", "tools", 0, "name"),
        _set("ada", "metadata", "timestamp"),
        _set("bigbox", "metadata", "properties", 0, "value"),
        _set([], "metadata", "component", "components"),
        _set("x", "metadata", "component", "components", 0, "name"),
        _set("x", "components", 0, "scope"),
        _set(3, "components"),
        _set({"x": 1}, "metadata", "component"),
        _set(None, "components", 0, "name"),
    ],
)
def test_the_sbom_has_only_the_crates_of_the_lock_file(
    repo: Path,
    change: Callable[[dict], None],
    capsys: pytest.CaptureFixture[str],
) -> None:
    sbom = _sbom()
    change(sbom)
    files = _wheel_files()
    files[SBOM] = json.dumps(sbom).encode()
    _put_wheel(files)
    _refused(capsys, "cyclonedx")


def test_a_random_serial_number_is_accepted_and_no_other_new_key(
    repo: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    files = _wheel_files()
    sbom = _sbom()
    sbom["serialNumber"] = SERIAL
    files[SBOM] = json.dumps(sbom).encode()
    _put_wheel(files)
    assert _run() == 0, capsys.readouterr().err
    sbom["annotations"] = SERIAL
    files[SBOM] = json.dumps(sbom).encode()
    _put_wheel(files)
    _refused(capsys, "a key of the list")


@pytest.mark.parametrize(
    "text",
    ["{", "[]", '{"bomFormat": "x", "bomFormat": "CycloneDX"}'],
)
def test_an_sbom_that_cannot_be_read_as_one_is_refused(
    repo: Path,
    text: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    files = _wheel_files()
    files[SBOM] = text.encode()
    if text.startswith('{"'):
        files[SBOM] = files[SBOM][:-1] + b"," + json.dumps(_sbom()).encode()[1:]
    _put_wheel(files)
    _refused(capsys, "cyclonedx")


# --- the compiled part --------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        f"{LINUX}/ada/core/src/lib.rs",
        f"{MACOS}/ada/core/src/lib.rs",
        "/builds/grp/other/src/lib.rs",
        "/builds/grp/core-2/crates/x",
        "/builds/grp/core/notes/x",
        "/root/.cargo/registry/src/index.crates.io-0123456789abcdef/serde-1.0.1/src/lib.rs",
        f"{CARGO}/private-1.0.0/src/lib.rs",
        f"{CARGO}/serde-1.0.2/src/lib.rs",
        f"{CHECKOUT}/target/.cargo-home/config.toml",
        f"{WINDOWS}\\ada\\core",
        "c:/users/ada/core",
        "D:\\a\\other\\other\\src",
        "/u/ada/x",
        "/data/ada/x",
        "/scratch/ada/x",
        "/tmp/ada/x",
        "https://git.inner.example/x",
        f"https://{LOGIN}github.com/x",
        "https://github.com.inner.example/x",
        "http://bigbox/x",
        "ssh://git@github.com/x",
        "connect to 10.1.2.3 now",
        "8.8.8.8",
        "db.corp.internal",
        "printer.local",
    ],
)
@pytest.mark.parametrize("encoding", ["ascii", "utf-16-le"])
def test_a_private_text_in_the_compiled_part_is_refused_and_not_shown(
    repo: Path,
    text: str,
    encoding: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    files = _wheel_files()
    files[BINARY] = PROGRAM + b"\0" + text.encode(encoding) + b"\0\0"
    _put_wheel(files)
    assert _run() == 1
    err = capsys.readouterr().err
    assert BINARY in err
    assert text not in err


@pytest.mark.parametrize(
    "text",
    [
        "/rustc/0123456789abcdef/library/core/src/lib.rs",
        "std::sync::LocalKey",
        "version 1.2.3.4.5",
        "999.1.1.1",
        f"{CHECKOUT}/crates/spectrafit-core/src/lib.rs",
        f"{CHECKOUT}/target/release/deps/spectrafit_core.pdb",
    ],
)
def test_the_usual_text_of_a_compiled_part_passes(
    repo: Path,
    text: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    files = _wheel_files()
    files[BINARY] = PROGRAM + b"\0" + text.encode() + b"\0"
    _put_wheel(files)
    assert _run() == 0, capsys.readouterr().err


def test_machine_code_that_looks_like_the_shortest_path_passes(
    repo: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The distance of a call can be the bytes ``/U\\``; these are from a real build."""
    files = _wheel_files()
    files[BINARY] = PROGRAM + bytes.fromhex("4c89ef e82f555c00 4989c7 4889df")
    _put_wheel(files)
    assert _run() == 0, capsys.readouterr().err


# --- against this repository -----------------------------------------------------------


def test_the_lists_fit_this_repository() -> None:
    """What the script takes for given is what the build of this repository says."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    maturin = project["tool"]["maturin"]
    assert maturin["python-source"] == "python"
    assert maturin["python-packages"] == ["spectrafit_core"]
    assert maturin["module-name"] == "spectrafit_core._core"
    assert set(project["project"]) <= compare.PROJECT_KEYS
