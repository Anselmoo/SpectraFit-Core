"""The spectra and the settings of the comparison of the baselines with pybaselines.

The spectra, the settings and the tolerances were fixed before the first comparison.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pybaselines
from numpy.polynomial import polynomial
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from scipy.interpolate import CubicSpline

type Floats = NDArray[np.float64]

SEEDS = range(50)
POINTS = 1000
HALF_WINDOW = 40
ATOL_OF_LARGEST = 1e-9
"""Absolute tolerance of a repeated fit, as a part of the largest baseline value."""

RECORD = Path(__file__).with_name("baselines_self_variation.json")

ORACLE_SETTINGS: dict[str, dict[str, float | int]] = {
    "asls": {"lam": 1e6, "p": 0.01, "max_iter": 50, "tol": 1e-3},
    "airpls": {"lam": 1e6, "max_iter": 50, "tol": 1e-3},
    "arpls": {"lam": 1e5, "max_iter": 50, "tol": 1e-3},
    "modpoly": {"poly_order": 3, "max_iter": 250, "tol": 1e-3},
}


class Variation(BaseModel):
    """How far pybaselines moves when each value of a spectrum moves by its last bit."""

    model_config = ConfigDict(extra="forbid")

    relative: float
    of_largest: float


class SelfVariation(BaseModel):
    """The recorded basis of the tolerance of the repeated fits."""

    model_config = ConfigDict(extra="forbid")

    pybaselines: str
    seeds: int
    points: int
    rtol: float
    atol_of_largest: float
    variation: dict[str, Variation]


def load_record() -> SelfVariation:
    """Read the committed record."""
    return SelfVariation.model_validate(json.loads(RECORD.read_text(encoding="utf-8")))


def spectrum(seed: int) -> tuple[Floats, Floats]:
    """1000 points: a cubic polynomial (even seeds) or a cubic spline, three Gaussians, and noise.

    The noise is one part in 50 of the highest peak. The baseline stays above 0, as that of counts
    does: a smooth curve is only good to a part of its largest value, so next to a zero a
    relative comparison would test the rounding of the comparison program.
    """
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 1000.0, POINTS)
    t = x / 500.0 - 1.0
    if seed % 2 == 0:
        curve = 5.0 * polynomial.polyval(t, rng.uniform(-1.0, 1.0, 4))
    else:
        curve = CubicSpline(np.linspace(-1.0, 1.0, 6), rng.uniform(-5.0, 5.0, 6))(t)
    heights = rng.uniform(3.0, 10.0, 3)
    centres = rng.uniform(100.0, 900.0, 3)
    widths = rng.uniform(8.0, 25.0, 3)
    peaks = heights @ np.exp(-0.5 * ((x - centres[:, None]) / widths[:, None]) ** 2)
    noise = rng.normal(0.0, heights.max() / 50.0, POINTS)
    return x, 20.0 + curve + peaks + noise


def oracle(x: Floats, y: Floats, method: str, **settings: float) -> Floats:
    """The baseline of pybaselines."""
    fitter = pybaselines.Baseline(x_data=x)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return getattr(fitter, method)(y, **settings)[0]
