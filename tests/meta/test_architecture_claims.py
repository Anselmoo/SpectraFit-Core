"""The architecture pages name the parallel units that exist, with their limits.

The section on Rayon is compared with the Rust sources: every file that starts parallel work is
named in it, the limits are the constants of the code, and the one Jacobian it calls serial has no
parallel branch.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_CRATES = _ROOT / "crates"
_PAGES = ("ARCHITECTURE.md", "docs/contributor-guide/architecture.md")
_EXECUTOR = _CRATES / "spectrafit-graph/src/executor.rs"
_DIFFERENCES = _CRATES / "spectrafit-solver/src/finite_difference.rs"
_PARALLEL = re.compile(r"\.(into_par_iter|par_(iter|chunks)\w*)\(|rayon::(join|scope)\(")


def _section(page: str) -> str:
    text = (_ROOT / page).read_text(encoding="utf-8")
    _, heading, rest = text.partition("\n### Parallel work (Rayon)\n")
    assert heading, f"{page} has no section on Rayon"
    return re.split(r"\n(?:#{1,3} |---\n)", rest)[0]


def _constant(path: Path, name: str) -> int:
    found = re.search(rf"const {name}: usize = ([^;]+);", path.read_text(encoding="utf-8"))
    assert found, f"{path.name} has no constant {name}"
    match found[1].replace("_", "").split("<<"):
        case [value]:
            return int(value)
        case [value, shift]:
            return int(value) << int(shift)
        case _:
            raise AssertionError(found[1])


@pytest.mark.parametrize("page", _PAGES)
def test_the_section_names_the_parallel_units_that_exist(page: str) -> None:
    section = _section(page)
    for unit in ("block of points", "finite-difference column", "batch item"):
        assert f"| {unit} |" in section
    named = {
        name for path in re.findall(r"`([\w./-]+\.rs)`", section) for name in [Path(path).name]
    }
    parallel = {
        path.name
        for path in _CRATES.glob("*/src/**/*.rs")
        if _PARALLEL.search(path.read_text(encoding="utf-8"))
    }
    assert named == parallel


@pytest.mark.parametrize("page", _PAGES)
def test_the_section_states_the_limits_of_the_code(page: str) -> None:
    section = _section(page)
    per_thread = _constant(_EXECUTOR, "POINTS_PER_THREAD_CUTOFF")
    work = _constant(_EXECUTOR, "MIN_TOTAL_WORK_CUTOFF")
    block = _constant(_EXECUTOR, "BLOCK_POINTS")
    kilobytes = _constant(_EXECUTOR, "BLOCK_VALUES") * 8 // 1024
    evaluations = _constant(_DIFFERENCES, "MIN_EVALUATIONS")
    assert f"from {per_thread} points per thread and {work} operations on" in section
    assert f"blocks of {block} points" in section
    assert f"as fit into {kilobytes} kB" in section
    assert f"from {evaluations} evaluations" in section


@pytest.mark.parametrize("page", _PAGES)
def test_the_jacobian_called_serial_is_serial(page: str) -> None:
    assert "is computed on one thread, whatever its size" in _section(page)
    text = _EXECUTOR.read_text(encoding="utf-8")
    body = text.split("\nfn weighted_columns_into(", 1)[1].split("\n}\n", 1)[0]
    branch = "if stride == 1 && !scoping_active(cg) {"
    before, _, rest = body.partition(branch)
    assert rest, "the branch of one coordinate without scopes is gone"
    own = rest.split("\n    }\n", 1)[0]
    assert "return Ok(());" in own
    for part in (before, own):
        assert not _PARALLEL.search(part)
        assert "should_parallel" not in part


def test_the_dispatcher_names_the_same_units() -> None:
    text = (_CRATES / "spectrafit-solver/src/dispatch.rs").read_text(encoding="utf-8")
    comment = " ".join(re.findall(r"^\s*// ?(.*)$", text, flags=re.MULTILINE))
    assert "a block of points of a large curve, an FD Jacobian column, a batch item" in comment


def test_no_page_shows_a_point_as_the_parallel_unit() -> None:
    """The old text called the parallel work point-wise and showed a loop that is not in the code."""
    for page in _PAGES:
        text = (_ROOT / page).read_text(encoding="utf-8")
        assert not re.search(r"point-wise|par_chunks_exact|1-D point", text), page
