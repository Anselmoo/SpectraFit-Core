"""Structure-wire conformance — the repo's self-description must stay true.

The S-wires (:mod:`oracles.audit.structure_wires`) verify that the claims the
tree makes about *itself* have not drifted from the structure: hook
source-of-truth paths exist (S1), INDEX.yaml anchors are triggered or
self-declare MANUAL-ONLY (S2), doc owner-claims resolve to the real definition
(S3), the FFI stub is complete (S4), and the Rust/Python model lists agree (S5).

They are wired into ``run_audit`` (non-capping for now), but a wire that only
runs inside a heavy audit is easy to let rot. This pins them directly: the
moment a hook is re-scoped to a dead path, an anchor is advertised without a
trigger, a doc points at the wrong contract module, the FFI stub drifts, or the
model lists diverge, this test goes red in CI — fast, no benchmark run needed.

    uv run pytest tests/meta/test_structure_wires.py -q
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from oracles.audit.structure_wires import S_WIRES, run_structure_wires


def test_all_structure_wires_pass_on_this_repo() -> None:
    """Every S-wire must pass (or skip) — never fail — against the live tree."""
    results = run_structure_wires()
    failures = [f"{w.wire_id} {w.name}: {w.evidence}" for w in results if w.status == "fail"]
    assert not failures, "structure self-description has drifted:\n" + "\n".join(
        failures,
    )


@pytest.mark.parametrize("wire", S_WIRES, ids=lambda w: w.__name__)
def test_each_structure_wire_is_runnable(wire) -> None:
    """Each wire returns a well-formed WireResult and never raises."""
    result = wire()
    assert result.wire_id.startswith("S")
    assert result.status in {"pass", "fail", "skipped", "gap"}


_CRATES = Path(__file__).resolve().parents[2] / "crates"


def _library_lines() -> list[tuple[str, str]]:
    """``(file, line)`` for every line of the crates that no test configuration guards."""
    lines = []
    for path in sorted(_CRATES.glob("*/src/**/*.rs")):
        name = path.relative_to(_CRATES).as_posix()
        if name.endswith("tests.rs") or "/src/testing/" in name:
            continue
        library = re.split(r"(?m)^#\[cfg\(test\)\]\nmod \w+ \{", path.read_text(encoding="utf-8"))[
            0
        ]
        lines += [(name, line.strip()) for line in library.splitlines()]
    return lines


def test_no_model_type_lists_outside_the_primitive_enum() -> None:
    """What a kernel can do is stated by the kernel, not by a list of names elsewhere.

    The name of a kernel that takes its dimension from the node stands for any special case by
    name: it may occur in the table of the model types only.
    """
    pattern = re.compile(r'SEPARABLE_MODEL_TYPES|INVARIANT_MODEL_TYPES|"gaussian_nd"')
    hits = [(name, line) for name, line in _library_lines() if pattern.search(line)]
    assert hits == [("spectrafit-types/src/types.rs", 'GaussianNd => "gaussian_nd",')]


def test_the_solver_never_takes_a_parameter_key_apart() -> None:
    """The compiled graph knows the node and the position of every free and tied parameter."""
    pattern = re.compile(r"collect_free_param_specs|split_once\('\.'\)")
    solver = [line for name, line in _library_lines() if name.startswith("spectrafit-solver/")]
    assert solver
    assert [line for line in solver if pattern.search(line)] == []


def test_the_matches_over_kernels_and_primitives_have_no_catch_all() -> None:
    """A new kind of kernel or node has to be decided on in every one of these matches."""
    primitive = [
        line for name, line in _library_lines() if name.endswith("models/src/primitive.rs")
    ]
    assert any("match self" in line for line in primitive)
    models = (_CRATES / "spectrafit-models/src/lib.rs").read_text(encoding="utf-8")
    kernel = re.search(r"(?ms)^pub fn kernel\(.*?^\}", models)
    assert kernel is not None
    arms = [*primitive, *(line.strip() for line in kernel[0].splitlines())]
    assert [line for line in arms if re.match(r"(_|[a-z]\w*)( if .*)? =>", line)] == []


def test_no_report_or_bump_lambda_macros_in_crates() -> None:
    """The drivers end a run through their state, not through macros that return from a loop."""
    pattern = re.compile(
        r"macro_rules!\s*(report|bump_lambda|gate_plain_trial)|\b(report|bump_lambda|gate_plain_trial)!\(",
    )
    found = [
        f"{path.relative_to(_CRATES)}:{number}"
        for path in sorted(_CRATES.rglob("*.rs"))
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if pattern.search(line)
    ]
    assert found == []
