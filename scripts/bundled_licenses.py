#!/usr/bin/env python3
"""Write the licence file of a vendored script that holds other libraries inside it.

A minified bundle such as ``mermaid.min.js`` contains dozens of npm packages without their
licence texts. This script reads from the source map of the release which packages these
are and takes the texts from the npm packages of exactly those versions::

    uv run python scripts/bundled_licenses.py mermaid

It covers the assets with ``bundles`` in ``scripts/vendored_assets.toml``, a list of the packages that the
source map does not name (those of the same repository), and is needed only after an upgrade of one, with access to unpkg.com and registry.npmjs.org. The offline check
in ``scripts/check_vendored_assets.py`` fails while the licence file is of another script.

A package without a licence file is an error, never a gap in the output. Comments with a
copyright or licence line in the sources are added word for word, because some name a holder
that the licence file of the package does not, and the minified file has lost them.

Not found: a library that a package took over without a comment on its origin.

Exit codes: 0 written, 1 a package without a licence text, 2 usage error.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import tarfile
import tomllib
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

REPO = Path(__file__).resolve().parents[1]
MANIFEST = Path(__file__).resolve().parent / "vendored_assets.toml"
TIMEOUT_S = 60

# A path of the pnpm store, `.pnpm/d3-path@3.1.0/node_modules/d3-path/`. A package that is itself a
# bundle names what is inside it with such paths in its comments.
_PACKAGE = re.compile(
    r"\.pnpm/(?:@[^+/@]+\+)?[^@/]+@([^/_(]+)[^/]*/node_modules/((?:@[^/\s]+/)?[^/\s]+)/",
)
_LICENSE_FILE = re.compile(
    r"(licen[cs]e|copying|notice|third-?party-?notices)(\.(md|txt))?",
    re.IGNORECASE,
)
_COMMENT = re.compile(r"/\*.*?\*/|(?:^[ \t]*//[^\n]*\n)+", re.DOTALL | re.MULTILINE)
_NOTICE = re.compile(r"copyright\b(?!\s*\{)|licen[cs]e", re.IGNORECASE)
_RULE = "=" * 78


class Package(NamedTuple):
    """An npm package at one version."""

    name: str
    version: str


def packages_in(source_map: dict) -> set[Package]:
    """Return the packages whose sources are in the bundle of `source_map`."""
    texts = [*source_map["sources"], *(text or "" for text in source_map["sourcesContent"])]
    return {Package(name, version) for t in texts for version, name in _PACKAGE.findall(t)}


def notices_in(source_map: dict) -> list[str]:
    """Return the comments of the third-party sources that name a copyright or a licence."""
    found: dict[str, None] = {}
    for path, text in zip(source_map["sources"], source_map["sourcesContent"], strict=True):
        if "node_modules/" not in path:
            continue
        for comment in _COMMENT.findall(text or ""):
            if _NOTICE.search(comment) and r"\textcopyright" not in comment:
                found[comment.strip()] = None
    return list(found)


def fetch(url: str) -> bytes:
    """Return the body of `url`, one of the two hosts of the module docstring."""
    with urllib.request.urlopen(url, timeout=TIMEOUT_S) as response:
        return response.read()


def license_of(package: Package) -> tuple[str, list[str]]:
    """Return the licence that `package` states and the texts of its licence files."""
    quoted = package.name.replace("/", "%2f")
    meta = json.loads(fetch(f"https://registry.npmjs.org/{quoted}/{package.version}"))
    texts = []
    with tarfile.open(fileobj=io.BytesIO(fetch(meta["dist"]["tarball"]))) as archive:
        for member in archive.getmembers():
            name = member.name.partition("/")[2]
            if (
                member.isfile()
                and _LICENSE_FILE.fullmatch(name)
                and (f := archive.extractfile(member))
            ):
                texts.append(f.read().decode("utf-8").replace("\r\n", "\n").strip())
    return meta.get("license") or "see the text", texts


def _joined(text: str) -> str:
    return " ".join(re.sub(r"[/*]", " ", text).split())


def render(title: str, licenses: dict[Package, tuple[str, list[str]]], notices: list[str]) -> str:
    """Return the licence file: packages with the same text share a section."""
    sections: dict[str, list[str]] = {}
    for package, (license_id, texts) in sorted(licenses.items()):
        body = "\n\n".join(texts)
        sections.setdefault(body, []).append(f"{package.name} {package.version} ({license_id})")
    parts = [f"{title}\nWritten by scripts/bundled_licenses.py from the npm packages; do not edit."]
    parts += [
        f"{_RULE}\n" + "\n".join(names) + f"\n{_RULE}\n\n{text}" for text, names in sections.items()
    ]
    known = _joined("\n".join(sections))
    further = [notice for notice in notices if _joined(notice) not in known]
    if further:
        parts.append(f"{_RULE}\nNotices in the sources of these packages\n{_RULE}")
        parts += further
    return "\n\n".join(parts) + "\n"


def title_of(asset: dict) -> str:
    """Return the first line of the licence file of `asset`, which names the exact script."""
    script = f"{asset['name']} {asset['version']} (SHA-256 {asset['sha256']})"
    return f"Licences of {script} and of the libraries inside it"


def main(argv: list[str] | None = None) -> int:
    """Write the licence file of one asset; returns the exit code."""
    assets = {a["name"]: a for a in tomllib.loads(MANIFEST.read_text())["asset"] if "bundles" in a}
    parser = argparse.ArgumentParser(description="Write the licence file of a vendored bundle.")
    parser.add_argument("asset", choices=sorted(assets))
    asset = assets[parser.parse_args(argv).asset]
    source_map = json.loads(fetch(asset["url"] + ".map"))
    named = {Package(*entry.rsplit(" ", 1)) for entry in asset["bundles"]}
    packages = sorted(packages_in(source_map) | named | {Package(asset["name"], asset["version"])})
    with ThreadPoolExecutor(8) as pool:
        licenses = dict(zip(packages, pool.map(license_of, packages), strict=True))
    if missing := [f"{p.name} {p.version}" for p, (_, texts) in licenses.items() if not texts]:
        print(f"no licence text in the package of: {', '.join(missing)}", file=sys.stderr)
        return 1
    text = render(title_of(asset), licenses, notices_in(source_map))
    (REPO / asset["license"]).write_text(text, encoding="utf-8")
    print(f"{asset['license']}: {len(packages)} packages")
    return 0


if __name__ == "__main__":
    sys.exit(main())
