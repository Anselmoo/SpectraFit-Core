r"""Generate the mpmath reference table for four kernels of elementary functions.

``closed_form_reference.csv`` holds value and derivatives of

- ``hill``: $A / (1 + (x_{1/2}/x)^n)$, with $x$ from $10^{-3}$ to $10^3$;
- ``logarithmic``: $A \ln(x + x_{\mathrm{off}})$, away from its zero;
- ``sinusoid``: $A \sin(\omega x + \varphi)$, away from its zeros and those of the cosine;
- ``gaussian2d_corr``: $A \exp(-(a^2 - 2 \rho a b + b^2) / (2 (1 - \rho^2)))$ with
  $a = (x - c_x)/\sigma_x$ and $b = (y - c_y)/\sigma_y$.

Near a zero of a sine or a logarithm the rounding of its argument alone is larger than any
relative bound, so the points keep a distance. In the same way the exponent $E$ of a Gaussian
costs $E$ times the rounding of its coordinates, so the points of ``gaussian2d_corr`` follow the
ridge of each peak.

Run from the repository root:

    uv run --with mpmath python crates/spectrafit-models/tests/data/gen_closed_form_reference.py [--dps N]
"""

from __future__ import annotations

import math

import mpmath as mp
from reference_table import folder, write


def hill(x, p):
    """Hill curve."""
    a, x_half, n = p
    return a / (1 + (x_half / x) ** n)


def logarithmic(x, p):
    """Shifted natural logarithm."""
    a, x_off = p
    return a * mp.log(x + x_off)


def sinusoid(x, p):
    """Sine wave."""
    a, omega, phase = p
    return a * mp.sin(omega * x + phase)


def gaussian2d_corr(x, p):
    """2-D Gaussian with correlated axes."""
    amplitude, cx, cy, sx, sy, rho = p
    a, b = (x[0] - cx) / sx, (x[1] - cy) / sy
    return amplitude * mp.exp(-(a * a - 2 * rho * a * b + b * b) / (2 * (1 - rho * rho)))


DECADES = [10.0 ** (k / 2) for k in range(-6, 7)]
HILL = [(p, DECADES) for p in ((1.0, 1.5, 0.5), (2.5, 1.5, 1.0), (0.7, 1.5, 4.0), (1.3, 0.2, -1.7))]

LOG_POINTS = (0.1, 0.35, 1.7, 4.4, 12.0, 37.0, 150.0)
LOGARITHMIC = [
    (p, [x for x in LOG_POINTS if x + p[1] > 0 and abs(math.log(x + p[1])) > 0.02])
    for p in ((1.0, 0.0), (2.5, 0.5), (-1.3, 3.0), (0.4, -0.05), (7.0, 100.0), (2.0, 7100.0))
]


def away_from_zeros(p, points):
    """The points where neither sine nor cosine is below 0.2."""
    angles = ((x, p[1] * x + p[2]) for x in points)
    return [x for x, t in angles if min(abs(math.sin(t)), abs(math.cos(t))) > 0.2]


WAVES = ((1.2, 3.1, 0.4), (0.5, 0.7, -1.1), (-2.0, 1.0, 2.0), (3.0, 12.5, 0.0))
WAVE_POINTS = [-0.95 + 0.13 * k for k in range(18)]
SINUSOID = [(p, away_from_zeros(p, WAVE_POINTS)) for p in WAVES]

# In units of the widths: along the first axis, and across it in units of the width that is left there.
PLANE = [(a, b) for a in (-1.9, -0.6, 0.3, 1.4) for b in (-1.6, -0.5, 0.8)]
PEAKS = (
    (2.5, 0.3, -0.4, 0.8, 1.7, 0.0),
    (1.0, 0.0, 0.0, 1.0, 1.0, 0.5),
    (0.7, -1.2, 2.0, 0.3, 2.2, -0.7),
    (1.5, 0.1, 0.2, 1.0, 0.5, 0.95),
    (1.5, 0.1, 0.2, 1.0, 0.5, -0.95),
)


def on_the_peak(p):
    """``PLANE`` along and across the ridge of the peak, so that no set lies in a far tail."""
    rho = p[5]
    narrow = math.sqrt(1 - rho * rho)
    return [(p[1] + a * p[3], p[2] + (rho * a + narrow * b) * p[4]) for a, b in PLANE]


GAUSSIAN2D_CORR = [(p, on_the_peak(p)) for p in PEAKS]

SHAPES = {
    "hill": (hill, HILL),
    "logarithmic": (logarithmic, LOGARITHMIC),
    "sinusoid": (sinusoid, SINUSOID),
    "gaussian2d_corr": (gaussian2d_corr, GAUSSIAN2D_CORR),
}

if __name__ == "__main__":
    write(folder() / "closed_form_reference.csv", SHAPES)
