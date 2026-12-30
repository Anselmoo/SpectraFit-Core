"""Every vendored web asset carries its licence, and a bundle those of the libraries inside it."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

import bundled_licenses as bundled
import check_vendored_assets as vendored

SOURCE_MAP = {
    "sources": [
        "../src/own.ts",
        "../../node_modules/.pnpm/d3-path@3.1.0/node_modules/d3-path/src/path.js",
        "../../node_modules/.pnpm/@scope+tool@1.2.3_peer@4.0.0/node_modules/@scope/tool/a.js",
        "../../parser/dist/parser.mjs",
    ],
    "sourcesContent": [
        "/* Copyright: our own */",
        "// Copyright 2011 Someone\nx();\n/* no notice */",
        None,
        "// ../../node_modules/.pnpm/inner@0.3.1_x@1.0.0/node_modules/inner/lib/index.js",
    ],
}


def test_every_vendored_asset_has_its_licence() -> None:
    problems = {a["name"]: vendored.license_problem(a) for a in vendored.load_assets()}
    assert not {name: problem for name, problem in problems.items() if problem}


@pytest.mark.parametrize(
    ("asset", "problem"),
    [
        ({}, "no licence file"),
        ({"license": "missing.txt"}, "missing or empty"),
        ({"license": "empty.txt"}, "missing or empty"),
        ({"license": "old.txt", "bundles": []}, "another script"),
        ({"license": "old.txt", "bundles": [], "version": "1"}, "another script"),
        ({"license": "old.txt", "bundles": [], "version": "1", "sha256": "a"}, None),
        ({"license": "old.txt"}, None),
    ],
)
def test_a_licence_problem_is_named(
    asset: dict,
    problem: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(vendored, "REPO", tmp_path)
    (tmp_path / "empty.txt").write_text("\n")
    title = bundled.title_of({"name": "lib", "version": "1", "sha256": "a"})
    (tmp_path / "old.txt").write_text(f"{title}\ntext")
    found = vendored.license_problem({"name": "lib", "version": "2", "sha256": "b", **asset})
    assert found is None if problem is None else problem in (found or "")


def test_the_packages_and_notices_of_a_bundle_come_from_its_source_map() -> None:
    assert bundled.packages_in(SOURCE_MAP) == {
        ("d3-path", "3.1.0"),
        ("@scope/tool", "1.2.3"),
        ("inner", "0.3.1"),
    }
    assert bundled.notices_in(SOURCE_MAP) == ["// Copyright 2011 Someone"]


def test_packages_with_one_text_share_a_section() -> None:
    licenses = {
        bundled.Package("b", "2"): ("ISC", ["Same text"]),
        bundled.Package("a", "1"): ("MIT", ["Same text"]),
    }
    text = bundled.render("Title", licenses, ["/* Same  text */", "/* Copyright X */"])
    assert text.count("Same") == 1
    assert "a 1 (MIT)\nb 2 (ISC)" in text
    assert text.endswith("/* Copyright X */\n")
