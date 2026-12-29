"""Give every style sheet, script and image of the built docs site an address that changes with it.

Run after ``zensical build`` (``poe docs_build`` does):

    uv run --no-sync python scripts/version_site_assets.py site

A browser may keep ``stylesheets/extra.css`` from an earlier version of the site and show a new page
with it. The function catalogue then has filled black shapes for curves. This script adds the hash
of the content to every reference, ``extra.css?v=0a1b2c3d4e``: a changed file has a new address and
is fetched, an unchanged one stays in the cache. The files keep their names, so a page that is
itself old still finds everything it asks for. It also removes the build's own scripts from the site.

A style sheet that imports others or loads fonts is hashed after its own references are rewritten,
so a change in an imported file reaches the page. Files whose name carries a hash already, as those
of the theme do, are left alone. Running the script twice changes nothing.
"""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

ASSETS = frozenset(
    {".css", ".gif", ".ico", ".jpg", ".js", ".png", ".svg", ".webp", ".woff", ".woff2"},
)
"""Suffixes of the files that get a versioned address."""
HASHED_NAME = re.compile(r"\.[0-9a-f]{8,}\.")
TAG = re.compile(r"<(?:link|script|img|source)\b[^>]*>", re.IGNORECASE)
ATTRIBUTE = re.compile(r"""(?P<head>\s(?:href|src)=)(?P<quote>["']?)(?P<url>[^"'\s>]+)(?P=quote)""")
CSS_REFERENCE = re.compile(
    r"""(?P<head>@import\s+|url\(\s*)(?P<quote>["']?)(?P<url>[^"'()\s;]+)(?P=quote)""",
)
CSS_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
VERSION = re.compile(r"\?v=[0-9a-f]{10}$")


def find(url: str, folder: Path, root: Path) -> Path | None:
    """Return the file of the site that ``url`` names, or ``None`` for anything else.

    An address from the root may begin with the folder the site is published under, as in
    ``/SpectraFit-Core/images/logo.svg`` on the error page.
    """
    if re.match(r"[a-z][a-z0-9+.-]*:|//", url, re.IGNORECASE):
        return None
    if url.startswith("/"):
        parts = Path(url.lstrip("/")).parts
        candidates = [root.joinpath(*parts[skip:]) for skip in (0, 1) if len(parts) > skip]
    else:
        candidates = [folder / url]
    for candidate in candidates:
        path = candidate.resolve()
        if path.is_file() and path.is_relative_to(root) and path.suffix.lower() in ASSETS:
            return None if HASHED_NAME.search(path.name) else path
    return None


class Site:
    """The built site; remembers the hash of every file it has read."""

    def __init__(self, root: Path) -> None:
        """Take the folder that ``zensical build`` wrote."""
        self.root = root.resolve()
        self.versions: dict[Path, str] = {}

    def version(self, path: Path) -> str:
        """Return the hash of a file, for a style sheet after its references are rewritten."""
        if path not in self.versions:
            self.versions[path] = ""  # style sheets that import each other must not recurse
            if path.suffix == ".css":
                self.rewrite_css(path)
            self.versions[path] = hashlib.sha256(path.read_bytes()).hexdigest()[:10]
        return self.versions[path]

    def reference(self, match: re.Match[str], folder: Path) -> str:
        """Return one reference with the version of its file."""
        address, mark, fragment = match["url"].partition("#")
        address = VERSION.sub("", address)
        path = None if "?" in address else find(address, folder, self.root)
        if path is None:
            return match[0]
        quote = match["quote"]
        return f"{match['head']}{quote}{address}?v={self.version(path)}{mark}{fragment}{quote}"

    def rewrite_css(self, path: Path) -> None:
        """Version the imports, fonts and images of a style sheet; comments stay as they are."""
        text = path.read_text(encoding="utf-8")
        out, position = [], 0
        for comment in [*CSS_COMMENT.finditer(text), None]:
            end = comment.start() if comment else len(text)
            code = text[position:end]
            out.append(CSS_REFERENCE.sub(lambda m: self.reference(m, path.parent), code))
            if comment:
                out.append(comment[0])
                position = comment.end()
        if (new := "".join(out)) != text:
            path.write_text(new, encoding="utf-8")

    def rewrite_page(self, path: Path) -> None:
        """Version the style sheets, scripts and images of a page."""
        text = path.read_text(encoding="utf-8")
        new = TAG.sub(
            lambda tag: ATTRIBUTE.sub(lambda m: self.reference(m, path.parent), tag[0]),
            text,
        )
        if new != text:
            path.write_text(new, encoding="utf-8")


def prune(root: Path) -> int:
    """Remove what the build copied from ``docs/`` but no page needs; return the number of files.

    These are the scripts and data the pages are generated from, whose names start with ``_``, and
    the text blocks under ``includes/``. The example scripts a reader may want stay.
    """
    unused = [p for s in ("_*.py", "_*.toml", "__pycache__/*") for p in root.rglob(s)]
    unused += (root / "includes").glob("*")
    for path in unused:
        path.unlink()
    for folder in [root / "includes", *root.rglob("__pycache__")]:
        if folder.is_dir():
            folder.rmdir()
    return len(unused)


def main(argv: list[str]) -> int:
    """Rewrite the site in the given folder."""
    root = Path(argv[0] if argv else "site")
    if not (root / "index.html").is_file():
        print(f"ERROR {root}/index.html is missing: build the site first", file=sys.stderr)
        return 1
    removed = prune(root)
    site = Site(root)
    pages = sorted(root.rglob("*.html"))
    for page in pages:
        site.rewrite_page(page)
    print(f"[assets] {len(site.versions)} files versioned in {len(pages)} pages, {removed} removed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
