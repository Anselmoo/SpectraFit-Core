"""The Python blocks of the pages a new user reads run as printed."""

from __future__ import annotations

import re
import runpy
import textwrap
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_BLOCK = re.compile(r"^( *)```python\n(.*?)^\1```", re.DOTALL | re.MULTILINE)
_PAGES = (
    "README.md",
    "docs/getting-started/quickstart.md",
    "docs/how-to/handling-errors.md",
    "docs/reference/batch-fit.md",
    "docs/reference/multistart.md",
    "docs/reference/wire-compatibility.md",
    "docs/tutorials/gallery/multi_dataset.md",
)


def _run(page: str, folder: Path) -> None:
    """Run the blocks of a page as one script; a gallery snippet is run by its own script."""
    text = (_ROOT / page).read_text(encoding="utf-8")
    blocks = [textwrap.dedent(body) for _, body in _BLOCK.findall(text) if "--8<--" not in body]
    assert blocks, f"{page} has no Python block"
    script = folder / "example.py"
    script.write_text("\n".join(blocks), encoding="utf-8")
    runpy.run_path(str(script), run_name="example")


@pytest.mark.parametrize("page", _PAGES)
def test_the_blocks_run(page: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MPLBACKEND", "agg")
    _run(page, tmp_path)


def test_the_page_on_errors_prints_what_it_shows(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    page = "docs/how-to/handling-errors.md"
    _run(page, tmp_path)
    shown = re.findall(r"```text\n(.*?)```", (_ROOT / page).read_text(encoding="utf-8"), re.DOTALL)
    assert shown == [capsys.readouterr().out]


@pytest.mark.parametrize("page", ["README.md", "docs/getting-started/quickstart.md"])
def test_the_first_fit_prints_the_numbers_shown(
    page: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    _run(page, tmp_path)
    number = re.compile(r"(?:value|stderr)=([-\d.e]+)")
    printed = [float(value) for value in number.findall(capsys.readouterr().out)]
    text = (_ROOT / page).read_text(encoding="utf-8")
    output = next(block for block in text.split("```text\n")[1:] if "ParameterResult" in block)
    shown = [float(value) for value in number.findall(output.split("```")[0])]
    assert len(shown) == 6
    assert printed == pytest.approx(shown, rel=1e-9)


def test_the_fit_of_a_file_prints_what_it_shows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The example that loads a file, fits and plots leaves the plot and prints the lines shown."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MPLBACKEND", "agg")
    page = "docs/getting-started/quickstart.md"
    _run(page, tmp_path)
    section = (_ROOT / page).read_text(encoding="utf-8").split("## Your own file")[1]
    shown = section.split("```text\n")[1].split("```")[0]
    assert shown in capsys.readouterr().out
    assert (tmp_path / "fit.png").stat().st_size > 0
