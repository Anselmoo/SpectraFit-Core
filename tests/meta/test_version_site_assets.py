"""The addresses of the docs site's files change when, and only when, their content does."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "version_site_assets.py"
SURFACES = ("pyproject.toml", ".gitlab/65-docs.yml", ".github/workflows/docs-pages.yml")

spec = importlib.util.spec_from_file_location("version_site_assets", SCRIPT)
assert spec
assert spec.loader
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

PAGE = """<link rel="stylesheet" href="../css/main.css"><script src="../js/a.js"></script>
<img src="../images/x.svg#only-light"><a href="../js/a.js">source</a>
<link rel="stylesheet" href="../css/theme.0123abcd.min.css">
<img src="https://example.org/x.svg"><img src="missing.svg">"""


@pytest.fixture
def site(tmp_path: Path) -> Path:
    """Build a small site: a page, a style sheet that imports another, a script and an image."""
    files = {
        "index.html": '<img src="images/x.svg">',
        "404.html": '<link rel="stylesheet" href="/Project/css/main.css"><img src="/images/x.svg">',
        "page/index.html": PAGE,
        "css/main.css": '/* @import "part.css" */\n@import "part.css";',
        "css/part.css": "a { background: url(../images/x.svg); }",
        "css/theme.0123abcd.min.css": "",
        "js/a.js": "1",
        "images/x.svg": "<svg/>",
    }
    for name, text in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return tmp_path


def _address(site: Path, page: str, name: str) -> str:
    found = re.search(rf"{re.escape(name)}(\?v=[0-9a-f]{{10}})?", (site / page).read_text())
    assert found, f"{name} is not on {page}"
    return found[0]


def test_every_kind_of_reference_is_versioned(site: Path) -> None:
    """Style sheets, scripts and images get a version, everything else stays."""
    assert module.main([str(site)]) == 0
    page = (site / "page/index.html").read_text()
    for name in ("main.css", "a.js", "x.svg"):
        assert "?v=" in _address(site, "page/index.html", name)
    assert re.search(r"x\.svg\?v=[0-9a-f]{10}#only-light", page), "the fragment comes last"
    for same in (
        'href="../js/a.js">source',
        "theme.0123abcd.min.css",
        "https://example.org/x.svg",
        '"missing.svg"',
    ):
        assert f"{same}" in page
    assert "?v=" in _address(site, "404.html", "main.css")
    assert "?v=" in _address(site, "404.html", "x.svg")
    css = (site / "css/main.css").read_text()
    assert css.startswith('/* @import "part.css" */')
    assert "?v=" in css


def test_a_change_in_an_imported_file_reaches_the_page(site: Path) -> None:
    """A page must not load the old manifest when only one of its parts changed."""
    module.main([str(site)])
    before = _address(site, "page/index.html", "main.css")
    script = _address(site, "page/index.html", "a.js")
    module.main([str(site)])
    assert _address(site, "page/index.html", "main.css") == before, "a second run changes nothing"
    (site / "css/part.css").write_text("a { color: red; }", encoding="utf-8")
    module.main([str(site)])
    assert _address(site, "page/index.html", "main.css") != before
    assert _address(site, "page/index.html", "a.js") == script


def test_a_missing_site_is_an_error(tmp_path: Path) -> None:
    """The step must not pass silently when the build wrote nothing."""
    assert module.main([str(tmp_path)]) == 1


@pytest.mark.parametrize("surface", SURFACES)
def test_every_build_versions_the_assets_after_zensical(surface: str) -> None:
    """The local build and both CI jobs run the script, and only after the site exists."""
    text = (ROOT / surface).read_text(encoding="utf-8")
    build = [m.start() for m in re.finditer(r"zensical build --clean", text)]
    runs = [m.start() for m in re.finditer(r"scripts/version_site_assets\.py", text)]
    assert build
    assert runs, f"{surface} does not run scripts/version_site_assets.py"
    assert min(runs) > min(build)


def test_the_scripts_of_the_build_are_removed(site: Path) -> None:
    """The generators and text blocks go, an example a reader may open stays."""
    gone = ("_render_a.py", "_data.toml", "includes/a.txt", "__pycache__/a.pyc")
    for name in (*gone, "examples/example.py"):
        path = site / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("1", encoding="utf-8")
    assert module.main([str(site)]) == 0
    assert not any((site / name).exists() for name in gone)
    assert (site / "examples/example.py").is_file()
