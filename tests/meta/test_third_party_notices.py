"""Tests for scripts/third_party_notices.py, which writes and checks ``THIRD_PARTY_NOTICES``.

The rules are tried on small crates in a temporary folder and with a stand-in for cargo, so
no test needs the sources of the real crates. Whether the file fits ``Cargo.lock`` is
checked by the script itself, in the jobs that the last tests name.
"""

from __future__ import annotations

import json
import re
import sys
import time
import tomllib
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import third_party_notices as notices

COMMAND = "python3 scripts/third_party_notices.py --check\n"


def _crate(
    folder: Path,
    name: str,
    licence: str,
    version: str = "1.0.0",
    **files: str,
) -> notices.Crate:
    """A crate whose files are given with ``__`` for ``-`` and without a suffix."""
    path = folder / f"{name}-{version}"
    path.mkdir()
    for file, text in files.items():
        (path / file.replace("__", "-")).write_text(text, encoding="utf-8")
    return notices.Crate(name, version, licence, path)


def _further(crate: str, file: str, *, include: bool) -> dict[str, Any]:
    return {"crate": crate, "file": file, "include": include, "reason": "Why."}


def test_equal_texts_share_a_section_and_versions_are_left_out(tmp_path: Path) -> None:
    crates = [
        _crate(tmp_path, "one", "MIT", LICENSE="Copyright A\n\nterms \n"),
        _crate(
            tmp_path,
            "two",
            "MIT OR Apache-2.0",
            LICENSE__MIT="Copyright A\n\nterms\n",
            LICENSE__APACHE="long",
        ),
        _crate(tmp_path, "two", "MIT/Apache-2.0", "2.0.0", LICENSE__MIT="Copyright A\r\n\r\nterms"),
        _crate(tmp_path, "three", "MIT", LICENSE="Copyright B"),
    ]
    text = notices.render(crates, {})
    assert "\none, two\nLicence: MIT\n\nCopyright A\n\nterms\n" in text
    assert "\nthree\nLicence: MIT\n\nCopyright B\n" in text
    assert "long" not in text
    assert "1.0.0" not in text


def test_a_choice_falls_on_a_licence_whose_text_is_there(tmp_path: Path) -> None:
    crate = _crate(tmp_path, "wide", "Zlib OR Apache-2.0 OR MIT", LICENSE__ZLIB="zlib text")
    assert "\nwide\nLicence: Zlib\n\nzlib text\n" in notices.render([crate], {})


@pytest.mark.parametrize(
    "licence",
    ["GPL-3.0-only", "MIT AND Unicode-3.0", "MIT OR LGPL-2.1-or-later", "Unlicense", ""],
)
def test_a_licence_without_a_decision_is_refused(tmp_path: Path, licence: str) -> None:
    crate = _crate(tmp_path, "new", licence, LICENSE="text")
    with pytest.raises(notices.Refusal, match=r"new 1\.0\.0: licence .* needs a decision"):
        notices.render([crate], {})


def test_a_crate_without_a_text_needs_one_for_its_version(tmp_path: Path) -> None:
    crate = _crate(tmp_path, "bare", "MIT")
    with pytest.raises(notices.Refusal, match=r"bare 1\.0\.0: no text of its licence MIT"):
        notices.render([crate], {})
    supplied = {"crates": ["bare 1.0.0"], "source": "x", "text": "Copyright C"}
    assert "\nbare\nLicence: MIT\n\nCopyright C\n" in notices.render(
        [crate],
        {"supplied": [supplied]},
    )
    old = {**supplied, "crates": ["bare 0.9.0"]}
    with pytest.raises(
        notices.Refusal,
        match=r"(?s)bare 1\.0\.0: no text.*bare 0\.9\.0 fits no linked crate",
    ):
        notices.render([crate], {"supplied": [old]})


def test_one_plain_file_does_not_say_which_of_two_licences_it_is(tmp_path: Path) -> None:
    crate = _crate(tmp_path, "vague", "MIT OR Apache-2.0", LICENSE="either")
    with pytest.raises(notices.Refusal, match=r"vague 1\.0\.0: no text"):
        notices.render([crate], {})


@pytest.mark.parametrize(
    "file",
    ["COPYING.EIGEN.MPL2", "NOTICE", "COPYRIGHT", "LICENSE__THIRD__PARTY"],
)
def test_a_further_notice_needs_a_decision(tmp_path: Path, file: str) -> None:
    crate = _crate(tmp_path, "more", "MIT", LICENSE="own", **{file: "further"})
    name = file.replace("__", "-")
    with pytest.raises(
        notices.Refusal,
        match=rf"more 1\.0\.0: {re.escape(name)} holds a further notice",
    ):
        notices.render([crate], {})
    copied = notices.render([crate], {"further": [_further("more", name, include=True)]})
    assert "\nmore, further notice\nWhy.\n\nfurther\n" in copied
    assert "further" not in notices.render(
        [crate],
        {"further": [_further("more", name, include=False)]},
    )


def _with_source(folder: Path, code: str) -> notices.Crate:
    crate = _crate(folder, "part", "MIT", LICENSE="Copyright (c) 2020 Own Name")
    (crate.folder / "src" / "deep").mkdir(parents=True)
    (crate.folder / "src" / "deep" / "x.rs").write_text(code, encoding="utf-8")
    return crate


@pytest.mark.parametrize(
    ("line", "holder"),
    [
        ("// Copyright (c) 2017 Other Name", "Other Name"),
        (" * Copyright (C) 1993-2004 by Other Name, Inc. All rights reserved.", "Other Name, Inc"),
        ("/* Copyright © 2005 Other Name <a@b.c> */", "Other Name"),
        ("// copyright Other Name.", "Other Name"),
        ("//! (c) 2019 Other Name", "Other Name"),
        ("// Copyright 2016 other and more developers.", "other and more developers"),
    ],
)
def test_a_holder_in_a_comment_needs_an_entry(tmp_path: Path, line: str, holder: str) -> None:
    crate = _with_source(tmp_path, f"fn f() {{}}\n{line}\n")
    assert notices.holders(crate) == {holder: "src/deep/x.rs"}
    with pytest.raises(
        notices.Refusal,
        match=rf"src/deep/x\.rs names the copyright holder '{holder}'",
    ):
        notices.render([crate], {})


@pytest.mark.parametrize(
    "line",
    [
        "// Copyright 2021 Own Name.",
        "// The above copyright notice shall be included",
        "// COPYRIGHT HOLDERS BE LIABLE",
        "// See the COPYRIGHT file",
        'let x = "Copyright 2020 Other Name";',
    ],
)
def test_what_names_no_further_holder_passes(tmp_path: Path, line: str) -> None:
    notices.render([_with_source(tmp_path, line + "\n")], {})


@pytest.mark.parametrize(
    ("line", "blanks"),
    [("// copyright{}!", 20_000), ("// (c) 2020 Other Name{}!", 100_000)],
)
def test_many_blanks_in_a_comment_do_not_slow_the_search(
    tmp_path: Path,
    line: str,
    blanks: int,
) -> None:
    """The time grows with the length of a line, not with its square.

    With the square, each of these lines takes several seconds of processor time. In
    proportion to the length it is a few milliseconds, so the bound is far from both.
    """
    crate = _with_source(tmp_path, line.format(" " * blanks) + "\n")
    start = time.process_time()
    notices.holders(crate)
    assert time.process_time() - start < 1.0


def test_a_holder_behind_many_blanks_is_found(tmp_path: Path) -> None:
    blanks = " " * 2_000
    crate = _with_source(tmp_path, f"// copyright{blanks}(c){blanks}2020 Other Name{blanks}<a@b.c>")
    assert notices.holders(crate) == {"Other Name": "src/deep/x.rs"}


def _link(crate: notices.Crate, file: str, target: Path) -> None:
    (crate.folder / file).unlink(missing_ok=True)
    (crate.folder / file).symlink_to(target)


@pytest.mark.parametrize("file", ["LICENSE", "NOTICE", "src/deep/x.rs"])
def test_a_link_out_of_the_crate_is_refused(tmp_path: Path, file: str) -> None:
    """Neither a licence text, a further notice nor a source file may come from elsewhere."""
    crate = _with_source(tmp_path, "// Terms.\n")
    (crate.folder / "NOTICE").write_text("further", encoding="utf-8")
    data = {
        "further": [_further("part", "NOTICE", include=True)],
        "inside": [{"crate": "part", "file": "src/deep/x.rs", "reason": "W.", "marker": "Terms."}],
    }
    notices.render([crate], data)
    (tmp_path / "outside").write_text("Terms.", encoding="utf-8")
    _link(crate, file, tmp_path / "outside")
    with pytest.raises(notices.Refusal, match=rf"part 1\.0\.0: {file} lies outside the crate"):
        notices.render([crate], data)


def test_a_link_inside_the_crate_is_followed(tmp_path: Path) -> None:
    crate = _crate(tmp_path, "one", "MIT", TERMS="own text")
    _link(crate, "LICENSE", Path("TERMS"))
    assert "\nown text\n" in notices.render([crate], {})


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        ("plain é ©\nsecond", "plain é ©\nsecond"),
        ("a\n::error::x", "a\n: :error::x"),
        ("a\n  ::error::x", "a\n  : :error::x"),
        ("a\n\t::error::x", "a\n\\t::error::x"),
        ("a::b", "a::b"),
        ("+##[stop-commands]tok", "+# #[stop-commands]tok"),
        ("###[x]", "## #[x]"),
        ("\x1b[31mred\r\x1b[0K", "\\x1b[31mred\\r\\x1b[0K"),
        ("one\u2028two", "one\\u2028two"),
        ("", ""),
    ],
)
def test_text_for_the_log_holds_no_command(text: str, shown: str) -> None:
    assert notices.for_log(text) == shown


def test_a_notice_inside_the_code_is_copied_and_must_still_be_there(tmp_path: Path) -> None:
    crate = _with_source(tmp_path, "// Copyright 2017 Other Name\n//\n// Terms of it.\n")
    entry = {"crate": "part", "file": "src/deep/x.rs", "reason": "Why."}
    full = {**entry, "text": "Copyright 2017 Other Name\n\nTerms of it."}
    text = notices.render([crate], {"inside": [full]})
    assert "\npart, further notice\nWhy.\n\nCopyright 2017 Other Name\n\nTerms of it.\n" in text
    left_out = notices.render([crate], {"inside": [{**entry, "marker": "2017 Other Name"}]})
    assert "Other Name" not in left_out
    for changed in ({**full, "text": full["text"] + "\nMore."}, {**full, "file": "src/gone.rs"}):
        with pytest.raises(notices.Refusal, match="no longer holds"):
            notices.render([crate], {"inside": [changed]})


def test_a_text_from_elsewhere_needs_its_marker_in_the_crate(tmp_path: Path) -> None:
    crate = _with_source(tmp_path, "//! This is a port of FOO.\n")
    entry = {
        "crate": "part",
        "file": "src/deep/x.rs",
        "marker": "a port of FOO",
        "source": "https://example.org",
        "reason": "Why.",
        "text": "Notice of FOO",
    }
    assert "\nWhy.\n\nNotice of FOO\n" in notices.render([crate], {"inside": [entry]})
    with pytest.raises(notices.Refusal, match="no longer holds 'a port of BAR'"):
        notices.render([crate], {"inside": [{**entry, "marker": "a port of BAR"}]})
    with pytest.raises(notices.Refusal, match="gone fits no linked crate"):
        notices.render([crate], {"inside": [entry, {**entry, "crate": "gone"}]})


def test_a_reason_can_name_the_version(tmp_path: Path) -> None:
    crate = _crate(tmp_path, "more", "MIT", "4.5.6", LICENSE="own", NOTICE="further")
    entry = {**_further("more", "NOTICE", include=True), "reason": "At {version}."}
    assert "\nAt 4.5.6.\n" in notices.render([crate], {"further": [entry]})
    (crate.folder / "README.md").write_text("Copyright D", encoding="utf-8")
    part = {"crate": "more", "file": "README.md", "reason": "In {version}.", "text": "Copyright D"}
    assert "\nIn 4.5.6.\n" in notices.render([crate], {"further": [entry], "inside": [part]})


def test_a_holder_named_in_a_copied_file_is_settled(tmp_path: Path) -> None:
    crate = _with_source(tmp_path, "// Copyright 2017 Other Name\n")
    (crate.folder / "NOTICE").write_text("Copyright 2017 Other Name", encoding="utf-8")
    notices.render([crate], {"further": [_further("part", "NOTICE", include=True)]})
    with pytest.raises(notices.Refusal, match="names the copyright holder 'Other Name'"):
        notices.render([crate], {"further": [_further("part", "NOTICE", include=False)]})


def test_every_finding_is_named_at_once(tmp_path: Path) -> None:
    crates = [_crate(tmp_path, "a", "MIT"), _crate(tmp_path, "b", "GPL-3.0-only")]
    with pytest.raises(notices.Refusal) as refusal:
        notices.render(crates, {"further": [_further("gone", "NOTICE", include=True)]})
    assert len(str(refusal.value).splitlines()) == 3


def _fake_cargo(
    monkeypatch: pytest.MonkeyPatch,
    folder: Path,
    trees: dict[str, str],
) -> list[tuple[str, ...]]:
    calls: list[tuple[str, ...]] = []
    names = ["pyo3", "everywhere", "windows-only", "build-only"]
    for name in names:
        _crate(folder, name, "MIT", LICENSE=f"Copyright {name}")
    packages = [
        {
            "name": n,
            "version": "1.0.0",
            "license": "MIT",
            "source": "r",
            "manifest_path": str(folder / f"{n}-1.0.0" / "Cargo.toml"),
        }
        for n in names
    ]
    packages.append(
        {
            "name": "own",
            "version": "1.0.0",
            "license": "MIT",
            "source": None,
            "manifest_path": "own/Cargo.toml",
        },
    )

    def cargo(*args: str) -> str:
        calls.append(args)
        if args[0] == "metadata":
            return json.dumps({"packages": packages})
        return trees.get(
            args[args.index("--target") + 1],
            "own v1.0.0 (/x)\npyo3 v1.0.0\neverywhere v1.0.0\neverywhere v1.0.0 (*)\n",
        )

    monkeypatch.setattr(notices, "_cargo", cargo)
    return calls


WINDOWS = {"x86_64-pc-windows-msvc": "own v1.0.0 (/x)\npyo3 v1.0.0\nwindows-only v1.0.0\n"}


def test_the_crates_of_all_platforms_are_joined(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls = _fake_cargo(monkeypatch, tmp_path, WINDOWS)
    assert [crate.name for crate in notices.linked_crates()] == [
        "everywhere",
        "pyo3",
        "windows-only",
    ]
    trees = [call for call in calls if call[0] == "tree"]
    assert [call[call.index("--target") + 1] for call in trees] == list(notices.TARGETS)
    assert all(
        "--locked" in call and "normal,no-proc-macro" in call and "pyo3/extension-module" in call
        for call in trees
    )


def test_a_tree_that_was_not_read_is_refused(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _fake_cargo(monkeypatch, tmp_path, {"x86_64-apple-darwin": ""})
    with pytest.raises(notices.Refusal, match="no dependency tree for x86_64-apple-darwin"):
        notices.linked_crates()


def test_check_fails_on_a_missing_and_on_a_stale_crate(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data = tmp_path / "data.toml"
    data.write_text("", encoding="utf-8")
    _fake_cargo(monkeypatch, tmp_path, WINDOWS)
    monkeypatch.setattr(notices, "DATA", data)
    assert notices.main(["--write"]) == 1
    assert "standard library section in data.toml is for no version" in capsys.readouterr().err
    monkeypatch.setattr(notices, "RUST_PLACES", {})
    monkeypatch.setattr(notices, "NOTICES", tmp_path / "NOTICES")
    assert notices.main(["--write"]) == 0
    assert notices.main(["--check"]) == 0
    written = notices.NOTICES.read_text(encoding="utf-8")
    for other in (
        written.replace("windows-only", "gone"),
        written + "\nstale\n",
        written.replace("Copyright pyo3", ""),
    ):
        assert other != written
        notices.NOTICES.write_text(other, encoding="utf-8")
        assert notices.main(["--check"]) == 1
        assert "third_party_notices.py --write" in capsys.readouterr().err
        assert notices.NOTICES.read_text(encoding="utf-8") == other


def test_what_a_crate_says_reaches_the_log_without_commands(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Both ways to the log, the findings and the difference, go through ``for_log``."""
    data = tmp_path / "data.toml"
    data.write_text("", encoding="utf-8")
    _fake_cargo(monkeypatch, tmp_path, WINDOWS)
    monkeypatch.setattr(notices, "DATA", data)
    monkeypatch.setattr(notices, "RUST_PLACES", {})
    monkeypatch.setattr(notices, "NOTICES", tmp_path / "NOTICES")
    assert notices.main(["--write"]) == 0
    folder = tmp_path / "pyo3-1.0.0"
    (folder / "LICENSE").write_text("##[error]x\x1b[0K", encoding="utf-8")
    assert notices.main(["--check"]) == 1
    error = capsys.readouterr().err
    assert "+# #[error]x\\x1b[0K" in error
    assert "##[" not in error
    (folder / "NOTICE\n::error::x").write_text("further", encoding="utf-8")
    assert notices.main(["--check"]) == 1
    error = capsys.readouterr().err
    assert "\n: :error::x holds a further notice" in error


def test_both_pipelines_run_the_check() -> None:
    gitlab = (ROOT / ".gitlab/30-test.yml").read_text(encoding="utf-8")
    job = re.split(r"\n(?=[\w.:-]+:\n)", gitlab.split("\ntest:rust:\n", 1)[1])[0]
    assert COMMAND in job
    assert COMMAND in (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")


def test_every_wheel_platform_is_covered() -> None:
    """A platform that is added to the wheel matrix needs its target in the script."""
    targets = {
        ("ubuntu-latest", "x86_64"): {"x86_64-unknown-linux-gnu"},
        ("ubuntu-24.04-arm", "aarch64"): {"aarch64-unknown-linux-gnu"},
        ("macos-latest", "aarch64-apple-darwin"): {"aarch64-apple-darwin"},
        ("macos-latest", "x86_64-apple-darwin"): {"x86_64-apple-darwin"},
        ("windows-latest", "x86_64"): {"x86_64-pc-windows-msvc"},
    }
    workflow = (ROOT / ".github/workflows/build-wheels.yml").read_text(encoding="utf-8")
    matrix = re.findall(r"- os: (\S+)\n\s+target: (\S+)\n", workflow)
    assert set(matrix) == set(targets)
    assert set().union(*targets.values()) == set(notices.TARGETS)


def test_the_wheel_and_the_sdist_carry_the_file() -> None:
    assert 'license-files = ["LICENSE", "THIRD_PARTY_NOTICES"]' in (
        ROOT / "pyproject.toml"
    ).read_text(encoding="utf-8")


def test_the_package_metadata_name_every_licence_of_the_notices() -> None:
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    named = metadata["project"]["license"].split(" AND ")
    text = (ROOT / "THIRD_PARTY_NOTICES").read_text(encoding="utf-8")
    data = tomllib.loads(notices.DATA.read_text(encoding="utf-8"))
    copied = [
        *data["ported"],
        data["standard_library"],
        *(entry for entry in data["further"] if entry["include"]),
        *(entry for entry in data["inside"] if "text" in entry),
    ]
    used = re.findall(r"^Licence: (.+)$", text, re.MULTILINE)
    used += [part for entry in copied for part in entry["licence"].split(" AND ")]
    assert sorted(named) == sorted(set(used))


def _places(root: Path, *texts: str) -> None:
    for place, text in zip(notices.RUST_PLACES, texts, strict=True):
        (root / place).parent.mkdir(parents=True, exist_ok=True)
        (root / place).write_text(text, encoding="utf-8")


def test_the_standard_library_section_fits_the_rust_of_every_wheel_build(tmp_path: Path) -> None:
    data = {"standard_library": {"rust": "1.2.3"}}
    script, workflow = "A=1\nRUST_VERSION=1.2.3\n", 'with:\n  rust-toolchain: "1.2.3"\n'
    image = "ARG RUST_VERSION=1.2.3\nFROM x\nARG RUST_VERSION\n"
    _places(tmp_path, script, image, workflow)
    notices.check_rust(data, tmp_path)
    for other in (
        (script.replace("1.2.3", "1.2.4"), image, workflow),
        (script, image.replace("1.2.3", "1.2.4"), workflow),
        (script, image, workflow.replace("1.2.3", "1.2.4")),
        (script, image, "with:\n  target: x\n"),
    ):
        _places(tmp_path, *other)
        with pytest.raises(notices.Refusal, match=r"standard library section .* is for 1\.2\.3"):
            notices.check_rust(data, tmp_path)


def test_the_standard_library_has_a_section(tmp_path: Path) -> None:
    library = {"rust": "1.2.3", "where": "Linked.", "text": "Copyright R"}
    text = notices.render(
        [_crate(tmp_path, "one", "MIT", LICENSE="own")],
        {"standard_library": library},
    )
    assert "\nThe standard library of Rust 1.2.3\nLinked.\n\nCopyright R\n" in text
