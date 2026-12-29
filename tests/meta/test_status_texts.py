"""The pages that name the status and the version fit the version of the package.

For a pre-release they name two versions, because a plain install gives the stable one. The release tool
writes neither the spelling of ``pip`` nor the stable version, so these sentences are changed by hand.
"""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from release_check import index_spelling  # ty: ignore[unresolved-import]

STAGES = {"a": "alpha", "b": "beta", "rc": "release candidate"}
INSTALL = ("README.md", "docs/index.md", "docs/getting-started/installation.md")
STATUS = ("README.md", "docs/getting-started/installation.md")
PAGES = ("LIMITATIONS.md", *INSTALL)
LEFTOVER = re.compile(r"for testing|--pre\b|ahead of the last release|the stable version|Stable: ")
"""Words that only a page of a pre-release has."""


def _version() -> str:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    return index_spelling(project["version"])


def _stable() -> str:
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    found = re.search(r"^## \[(\d+\.\d+\.\d+)\]", text, re.MULTILINE)
    assert found
    return found[1]


def _pages() -> dict[str, str]:
    """The text of each page on one line, without the marks of a quotation."""
    texts = {page: (ROOT / page).read_text(encoding="utf-8") for page in PAGES}
    return {
        page: re.sub(r"\s+", " ", re.sub(r"(?m)^> ?", "", text)) for page, text in texts.items()
    }


def _wrong(pages: dict[str, str], version: str, stable: str) -> list[str]:
    """Name each page and the sentence it lacks, or has although it should not."""
    found = re.search(r"\d(a|b|rc)\d+$", version)
    if not found:
        stage = "beta" if version.startswith("0.") else "stable"
        wanted = {page: [f"Status: {stage} ({version})"] for page in STATUS}
        wanted["README.md"].append(f"badge/status-{stage}-")
        wrong = [f"{page}: {hit}" for page, text in pages.items() for hit in LEFTOVER.findall(text)]
    else:
        stage = STAGES[found[1]]
        article = "an" if stage == "alpha" else "a"
        wanted = {
            page: [
                f"`pip install spectrafit-core` gives the stable version {stable};",
                f"This page describes {version}, {article} {stage} for testing.",
                f"by its exact version: `pip install spectrafit-core=={version}`.",
                "With `--pre`, `pip` takes the newest version, pre-releases included",
            ]
            for page in INSTALL
        }
        for page in STATUS:
            wanted[page].append(f"**Status: {stage} ({version}).** **Stable: {stable}.**")
        wanted["README.md"].append(f"badge/status-{stage.replace(' ', '%20')}-")
        wanted["LIMITATIONS.md"] = [
            f"`spectrafit-core` {version} is {article} **{stage}** for testing; the stable version is {stable}.",
        ]
        wrong = [
            f"{page}: =={other}"
            for page, text in pages.items()
            for other in re.findall(r"spectrafit-core==([\w.]*\w)", text)
            if other != version
        ]
    return wrong + [
        f"{page}: {sentence}"
        for page, sentences in wanted.items()
        for sentence in sentences
        if pages[page].count(sentence) != 1
    ]


def test_the_pages_fit_the_version() -> None:
    assert _wrong(_pages(), _version(), _stable()) == []


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("0.2.0a1", "0.2.0a2"),
        ("0.1.3", "0.1.2"),
        ("alpha", "beta"),
        ("status-alpha", "status-beta"),
        ("**Stable: 0.1.3.**", "**Stable: 0.1.2.**"),
        ("gives the stable version 0.1.3", "gives 0.2.0a1"),
        ("the newest version, pre-releases included", "a pre-release"),
    ],
)
def test_a_wrong_sentence_is_found(old: str, new: str) -> None:
    """Shown on made-up pages, so that it holds for every version."""
    install = (
        "`pip install spectrafit-core` gives the stable version 0.1.3; "
        "This page describes 0.2.0a1, an alpha for testing. It is installed "
        "by its exact version: `pip install spectrafit-core==0.2.0a1`. "
        "With `--pre`, `pip` takes the newest version, pre-releases included."
    )
    status = "**Status: alpha (0.2.0a1).** **Stable: 0.1.3.** "
    pages = {
        "README.md": "badge/status-alpha-orange " + status + install,
        "docs/index.md": install,
        "docs/getting-started/installation.md": status + install,
        "LIMITATIONS.md": "`spectrafit-core` 0.2.0a1 is an **alpha** for testing; "
        "the stable version is 0.1.3.",
    }
    assert _wrong(pages, "0.2.0a1", "0.1.3") == []
    changed = {page: text.replace(old, new) for page, text in pages.items()}
    assert changed != pages
    assert _wrong(changed, "0.2.0a1", "0.1.3")
    only_numbers = {page: text.replace("0.2.0a1", "0.2.0") for page, text in pages.items()}
    assert _wrong(only_numbers, "0.2.0", "0.2.0")
