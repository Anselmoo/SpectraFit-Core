"""The substitute for ``sha256sum`` answers as the real one, so a step means the same everywhere."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.meta.shell_tools import search_path, write_sha256sum

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the substitute is a script")

_A = "ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb"
_B = "3e23e8160039594a33894f6564e1b1348bbd7a0088d42c4acb73eeaed59c009d"
_CHECK = ("--strict", "--check", "list")


def _tools(folder: Path) -> list[str]:
    """The substitute, and the program of GNU if this machine has it: macOS may have another one."""
    tools = [str(write_sha256sum(folder))]
    real = shutil.which("sha256sum")
    if real:
        about = subprocess.run([real, "--version"], capture_output=True, text=True, check=False)
        if "GNU coreutils" in about.stdout:
            tools.append(real)
    return tools


@pytest.mark.parametrize(
    ("arguments", "listed", "code", "output"),
    [
        (("--", "a", "b"), "", 0, f"{_A}  a\n{_B}  b\n"),
        (("--", "a", "none"), "", 1, f"{_A}  a\n"),
        (_CHECK, f"{_A}  a\n{_B}  b\n", 0, "a: OK\nb: OK\n"),
        (_CHECK, f"{_A}  a", 0, "a: OK\n"),
        (_CHECK, f"{_A}  a\n{_A}  b\n", 1, "a: OK\nb: FAILED\n"),
        (_CHECK, f"{_A}  a\n{_A}  none\n", 1, "a: OK\nnone: FAILED open or read\n"),
        (_CHECK, f"{_A}  a\nno sum\n", 1, "a: OK\n"),
        # Not held: an empty line in the list, which a newer version of GNU passes over.
        (_CHECK, "", 1, ""),
    ],
)
def test_it_answers_as_the_real_one(
    tmp_path: Path,
    arguments: tuple[str, ...],
    listed: str,
    code: int,
    output: str,
) -> None:
    for name in ("a", "b"):
        (tmp_path / name).write_text(name, encoding="utf-8")
    (tmp_path / "list").write_text(listed, encoding="utf-8")
    for tool in _tools(tmp_path / "bin"):
        command = [tool, *arguments]
        done = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=False)
        assert (done.returncode, done.stdout) == (code, output), (tool, done.stderr)


def test_it_is_used_only_where_the_real_one_is_missing(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    folder = tmp_path / "bin"
    assert search_path(folder, str(empty)) == f"{empty}:{folder}"
    assert (folder / "sha256sum").exists()
    assert search_path(tmp_path / "other", str(folder)) == str(folder)
    assert not (tmp_path / "other").exists()
