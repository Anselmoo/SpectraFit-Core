"""The coverage runs skip one slow Rust test, which must run somewhere else.

``cargo test -- --skip`` ignores a name that matches nothing, so a renamed test would
quietly return to the instrumented runs, where it takes over four times as long.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SKIPPED = "the_rule_raises_the_success_rate_at_20_passes"
COVERAGE_RUNS = (".gitlab/30-test.yml", ".github/workflows/ci.yml", ".gitlab/tox.toml")


def test_the_skipped_test_exists() -> None:
    source = ROOT / "crates/spectrafit-solver/src/irls_boundary_rule_tests.rs"
    assert f"#[test]\nfn {SKIPPED}()" in source.read_text(encoding="utf-8")


def test_each_coverage_run_skips_exactly_this_test() -> None:
    for path in COVERAGE_RUNS:
        text = (ROOT / path).read_text(encoding="utf-8")
        assert re.findall(r"--skip (\w+)", text) == [SKIPPED], path


def test_the_uninstrumented_rust_job_skips_nothing() -> None:
    text = (ROOT / ".gitlab/30-test.yml").read_text(encoding="utf-8")
    job = text.split("\ntest:rust:\n")[1].split("\ntest:")[0]
    assert "cargo nextest run --workspace" in job
    assert "--skip" not in job
