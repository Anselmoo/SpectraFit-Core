#!/usr/bin/env python3
r"""Write ``tests/parity/fixtures/banded_smoothing_cov.json``: the covariance that smoothing leaves.

60 points with independent noise of 0.05 are smoothed with a Gaussian of a width of 5 points, cut at 4 widths, whose
weights add up to 1 at the ends of the data too. With the weights $W$ the noise then has the covariance matrix
$0.05^2\, W W^\mathsf{T}$, with a bandwidth of 40. In exact arithmetic it is positive definite, but its smallest
eigenvalues lie far below the rounding of its entries, so that no fit can use it.

Usage: ``uv run python scripts/generate_banded_smoothing_fixture.py [--check]``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

FIXTURE = Path(__file__).parents[1] / "tests" / "parity" / "fixtures" / "banded_smoothing_cov.json"
POINTS, WIDTH, NOISE = 60, 5.0, 0.05


def covariance() -> np.ndarray:
    """The dense covariance matrix of the smoothed points."""
    reach = int(4 * WIDTH)
    distance = np.subtract.outer(np.arange(POINTS), np.arange(POINTS))
    weights = np.where(abs(distance) <= reach, np.exp(-0.5 * (distance / WIDTH) ** 2), 0.0)
    weights /= weights.sum(axis=1, keepdims=True)
    return NOISE**2 * weights @ weights.T


def diagonals() -> list[list[float]]:
    """The diagonals of the covariance matrix that are not zero, the variances first."""
    matrix = covariance()
    return [np.diag(matrix, -d).tolist() for d in range(2 * int(4 * WIDTH) + 1)]


def document() -> dict[str, object]:
    """The fixture: the covariance as ``MeasurementData.noise`` takes it, and what it is."""
    band = diagonals()
    return {
        "description": f"noise of {NOISE} smoothed with a Gaussian of a width of {WIDTH:g} points",
        "generated_by": "scripts/generate_banded_smoothing_fixture.py",
        "noise": {
            "kind": "banded",
            "bandwidth": len(band) - 1,
            "diagonals": band,
        },
    }


def main() -> int:
    """Write the fixture, or with ``--check`` say whether it is up to date, to 12 digits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    if not parser.parse_args().check:
        FIXTURE.write_text(json.dumps(document()) + "\n", encoding="utf-8")
        return 0
    found = json.loads(FIXTURE.read_text(encoding="utf-8"))["noise"]["diagonals"]
    same = all(
        np.allclose(have, want, rtol=0, atol=1e-12 * NOISE**2)
        for have, want in zip(found, diagonals(), strict=True)
    )
    print("up to date" if same else f"{FIXTURE.name} differs: run this script without --check")
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
