"""Measure how far pybaselines moves with the last bit of its input, and write the record.

Run from the root of the repository::

    PYTHONPATH=. python tests/oracles/record_baselines_self_variation.py
"""

from __future__ import annotations

import numpy as np
import pybaselines

from tests.oracles.baseline_cases import (
    ATOL_OF_LARGEST,
    ORACLE_SETTINGS,
    POINTS,
    RECORD,
    SEEDS,
    SelfVariation,
    Variation,
    oracle,
    spectrum,
)

RTOL = 1e-6


def variation(method: str, seeds: range) -> Variation:
    """The largest change over the spectra when every value moves up or down by one bit."""
    relative = of_largest = 0.0
    for seed in seeds:
        x, y = spectrum(seed)
        up = np.random.default_rng(seed).random(y.size) < 0.5
        moved = np.nextafter(y, np.where(up, np.inf, -np.inf))
        before = oracle(x, y, method, **ORACLE_SETTINGS[method])
        change = np.abs(oracle(x, moved, method, **ORACLE_SETTINGS[method]) - before)
        relative = max(relative, float((change / np.abs(before)).max()))
        of_largest = max(of_largest, float(change.max() / np.abs(before).max()))
    return Variation(relative=relative, of_largest=of_largest)


def main() -> None:
    """Measure every method and write the file."""
    record = SelfVariation(
        pybaselines=pybaselines.__version__,
        seeds=len(SEEDS),
        points=POINTS,
        rtol=RTOL,
        atol_of_largest=ATOL_OF_LARGEST,
        variation={method: variation(method, SEEDS) for method in ORACLE_SETTINGS},
    )
    RECORD.write_text(record.model_dump_json(indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
