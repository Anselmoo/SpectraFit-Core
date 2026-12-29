r"""Generate the mpmath reference table for first-order kinetics behind a Gaussian instrument response.

``kinetic_reference.csv`` holds the populations of A, B and C in the scheme
$A \to B \to C$ with $k_1 = 1$ and thirteen $k_2$ from $10^{-2}$ to $10^{-12}$, after the convolution
with a Gaussian of $\sigma = 0.1$ and with the time zero at 0.4. Each is the integral

$$
\int_0^\infty N(t - t_0 - s; \sigma)\, \left[ e^{K s} \right]_{i A} \mathrm{d}s
$$

with the exponential of the matrix from ``mpmath.expm`` and a Gauss-Legendre rule, at 40 digits.
Nothing in it uses the eigenvalues or the closed form.

Run from the repository root:

    uv run --with mpmath python crates/spectrafit-models/tests/data/gen_kinetic_reference.py
"""

from __future__ import annotations

from pathlib import Path

import mpmath as mp
from mpmath.calculus.quadrature import GaussLegendre

SIGMA = 0.1
START = 0.4
SLOW = [10.0 ** (-2.0 - 10.0 * i / 12) for i in range(13)]
EARLY = (-0.3, -0.05, 0.0, 0.05, 0.15, 0.5, 1.0, 3.0, 10.0)
REACH = 14  # standard deviations; the Gaussian is 1e-43 of its height there


def exponential(k2, s):
    """$e^{K s}$; the digits that the squarings of a long time lose are added before."""
    lost = int(mp.log10(abs(s) + 1))
    with mp.workdps(mp.mp.dps + 2 * lost + 10):
        return mp.expm(mp.matrix([[-1, 0, 0], [1, -k2, 0], [0, k2, 0]]) * s)


def populations(t, k2, rule):
    """The three convolved populations at the time ``t``."""
    u, sigma = mp.mpf(t) - mp.mpf(START), mp.mpf(SIGMA)
    low, high = max(mp.mpf(0), u - REACH * sigma), u + REACH * sigma
    panels = int(mp.ceil((high - low) / (2 * sigma)))
    half = (high - low) / panels / 2
    middles = [low + (2 * panel + 1) * half for panel in range(panels)]
    before = [exponential(k2, middle) for middle in middles]
    total = mp.zeros(3, 1)
    for node, weight in rule:
        # exp(K (a + b)) is the product of the two.
        inside = exponential(k2, node * half)
        for middle, matrix in zip(middles, before, strict=True):
            part = weight * half * mp.npdf(u - middle - node * half, 0, sigma)
            total += part * (inside * matrix[:, 0])
    return list(total)


if __name__ == "__main__":
    mp.mp.dps = 40
    nodes = GaussLegendre(mp.mp).calc_nodes(4, mp.mp.prec + 20)
    lines = ["k2,t,a,b,c"]
    for slow in SLOW:
        times = [START + u for u in EARLY] + [START + u / slow for u in (0.3, 1.0, 4.0)]
        for time in times:
            values = populations(time, mp.mpf(slow), nodes)
            # Nothing leaves the scheme.
            all_of_it = mp.ncdf((mp.mpf(time) - mp.mpf(START)) / mp.mpf(SIGMA))
            assert abs(sum(values) - all_of_it) < mp.mpf(10) ** -25, (slow, time)
            cells = [slow, time, *map(float, values)]
            lines.append(",".join(repr(v) for v in cells))
    target = Path(__file__).parent / "kinetic_reference.csv"
    target.write_text("\n".join(lines) + "\n")
