#!/usr/bin/env python3
"""Generate the starts of the boundary rule's rate test in the solver crate.

Writes ``crates/spectrafit-solver/src/fixtures/irls_boundary_rule_units.json``:
for each bounded model (``free``, ``constrained``) the fit graph at the default
start, and the first 28 starts of ``tests/regression/irls_starts.py`` in the
order of ``keys``. The spectrum is not copied; the Rust test reads it from
``reproducibility/spectra/eelsdb-fe2o3-l23/``.

Usage:
    uv run --no-sync python scripts/generate_irls_boundary_rule_units.py          # write
    uv run --no-sync python scripts/generate_irls_boundary_rule_units.py --check  # exit 1 on drift
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "regression"))

from irls_starts import MODELS, SEED, draw_starts
from test_lm_success_implies_stationary import (
    DEFAULT,
    KEYS,
    _full,
    _graph,
    _ties,
)

OUT = ROOT / "crates/spectrafit-solver/src/fixtures/irls_boundary_rule_units.json"
N_STARTS = 28


def render() -> str:
    """The fixture text."""
    starts = draw_starts(SEED, N_STARTS)
    models = {
        model: {
            "graph": json.loads(_graph(_full(DEFAULT, _ties(model)), model).model_dump_json()),
            "starts": [[_full(start, _ties(model))[key] for key in KEYS] for start in starts],
        }
        for model in MODELS
    }
    return json.dumps({"seed": SEED, "keys": list(KEYS), "models": models}) + "\n"


def main() -> int:
    """Write the fixture, or compare it with ``--check``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="exit 1 if the file differs")
    text = render()
    if parser.parse_args().check:
        if OUT.read_text(encoding="utf-8") == text:
            return 0
        print(f"{OUT} differs from the generated text", file=sys.stderr)
        return 1
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
