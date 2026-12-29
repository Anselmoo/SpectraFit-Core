r"""Generate the mpmath reference table for the peaks with an exponential tail and their integrals.

``exp_conv_reference.csv`` holds value and derivatives, with $u = x - c$, of

- ``exp_conv_exp``: $A \frac{\lambda_1 \lambda_2}{\lambda_2 - \lambda_1}
  (e^{-\lambda_1 u} - e^{-\lambda_2 u})$ for $u \ge 0$, else 0, and its limit
  $A \lambda^2 u e^{-\lambda u}$ for equal rates;
- ``exp_conv_exp_step``: the integral of that peak from the onset;
- ``exp_gaussian_left``: $A \frac{\gamma}{2} \exp(\gamma u + \gamma^2\sigma^2/2)
  \,\mathrm{erfc}\frac{u + \gamma\sigma^2}{\sigma\sqrt 2}$;
- ``exp_gaussian_step``: the integral of the mirror image of that peak from $-\infty$.

Among the sets are rates that differ by $10^{-3}$, $10^{-6}$ and $10^{-9}$ of their size, equal
ones and negative ones. No point lies on the onset, where the slope of the peak jumps.

Run from the repository root:

    uv run --with mpmath python crates/spectrafit-models/tests/data/gen_exp_conv_reference.py [--dps N]
"""

from __future__ import annotations

import mpmath as mp
from reference_table import folder, write


def exp_conv_exp(x, p):
    """Two decays convolved, of area ``amplitude``."""
    a, c, l1, l2 = p
    u = x - c
    if u < 0:
        return mp.mpf(0)
    # A derivative at equal rates divides by their tiny difference.
    with mp.workdps(3 * mp.mp.dps):
        if l1 == l2:
            return a * l1 * l1 * u * mp.exp(-l1 * u)
        return a * l1 * l2 / (l2 - l1) * (mp.exp(-l1 * u) - mp.exp(-l2 * u))


def exp_conv_exp_step(x, p):
    """The integral of ``exp_conv_exp`` from the onset."""
    a, c, l1, l2 = p
    u = x - c
    if u < 0:
        return mp.mpf(0)
    with mp.workdps(3 * mp.mp.dps):
        if l1 == l2:
            return a * (1 - (1 + l1 * u) * mp.exp(-l1 * u))
        return a * (1 - (l2 * mp.exp(-l1 * u) - l1 * mp.exp(-l2 * u)) / (l2 - l1))


def tail(u, sigma, gamma):
    """Gaussian convolved with a decay towards high ``u``, of area 1."""
    z = (gamma * sigma - u / sigma) / mp.sqrt(2)
    return gamma / 2 * mp.exp(gamma**2 * sigma**2 / 2 - gamma * u) * mp.erfc(z)


def exp_gaussian_left(x, p):
    """Exponentially-modified Gaussian with its tail to low ``x``."""
    a, c, sigma, gamma = p
    return a * tail(c - x, sigma, gamma)


def exp_gaussian_step(x, p):
    r"""$A\,[\Phi(u/\sigma) - h(u)/\gamma]$, since the peak solves $h' = \gamma (N - h)$."""
    a, c, sigma, gamma = p
    u = x - c
    return a * (mp.erfc(-u / (sigma * mp.sqrt(2))) / 2 - tail(u, sigma, gamma) / gamma)


RATES = (
    (2.5, 0.3, 1.7, 0.6),
    (1.0, -2.0, 0.5, 4.0),
    (0.3, 7100.0, 80.0, 200.0),
    (1.5, 0.2, 0.8, 0.8),
    *((1.5, 0.2, 0.8, 0.8 * (1 + gap)) for gap in (1e-3, 1e-6, 1e-9)),
)
# In units of the longer decay.
DISTANCES = (-1.0, 1e-3, 0.03, 0.1, 0.3, 0.7, 1.1, 2.0, 3.0, 5.0, 8.0, 20.0, 40.0)
# With a negative rate the curve grows; the distances are in units of the faster change.
GROWING = (
    (1.0, 0.0, -2.0, 1.0),
    (1.0, 0.2, -0.4, 1.0),
    (1.5, -1.0, 1.7, -0.3),
    (0.7, 0.2, -0.3, -1.7),
    (1.5, 0.2, -0.8, -0.8 * (1 + 1e-6)),
    (1.5, 0.2, -0.8, -0.8),
)
RATE_SETS = [
    *((p, [p[1] + d / min(p[2:]) for d in DISTANCES]) for p in RATES),
    *((p, [p[1] + d / max(map(abs, p[2:])) for d in DISTANCES]) for p in GROWING),
]

# From a tail 100 times as long as the width to one 100 times shorter.
WIDTHS = (
    (2.5, 0.4, 0.8, 0.9),
    (1.0, -2.0, 0.3, 12.0),
    (2.5, 7100.0, 0.01, 80.0),
    (1.5, 0.0, 1.0, 0.01),
    (1.5, 0.0, 1.0, 0.15),
    (1.0, 0.0, 1.0, 100.0),
    (0.7, 1.0, 2.0, 5.0),
)
OFFSETS = (-9.0, -6.1, -4.2, -3.1, -1.7, -0.6, 0.0, 0.7, 1.3, 2.2, 3.4, 5.2, 7.1, 9.3)
LEFT_SETS = [(p, [p[1] - v * p[2] for v in OFFSETS]) for p in WIDTHS]
RIGHT_SETS = [(p, [p[1] + v * p[2] for v in OFFSETS]) for p in WIDTHS]

SHAPES = {
    "exp_conv_exp": (exp_conv_exp, RATE_SETS),
    "exp_conv_exp_step": (exp_conv_exp_step, RATE_SETS),
    "exp_gaussian_left": (exp_gaussian_left, LEFT_SETS),
    "exp_gaussian_step": (exp_gaussian_step, RIGHT_SETS),
}

if __name__ == "__main__":
    write(folder() / "exp_conv_reference.csv", SHAPES)
