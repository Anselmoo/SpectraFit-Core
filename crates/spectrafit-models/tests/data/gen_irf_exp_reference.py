r"""Generate the mpmath reference table for a decay behind a Gaussian instrument response.

``irf_exp_reference.csv`` holds value and derivatives of the closed form

$$
\frac{A}{2} \exp\left(\frac{\sigma^2}{2\tau^2} - \frac{t - t_0}{\tau}\right)
\mathrm{erfc}\frac{\sigma/\tau - (t - t_0)/\sigma}{\sqrt 2}
$$

at 40 digits. 500 points lie after the onset, on a grid that is even in the logarithm, with
$(t - t_0)/\tau$ from $10^{-3}$ to $10^3$ and $\sigma/\tau$ from $10^{-3}$ to $10^2$. As many lie at the
mirrored times before it.

Run from the repository root:

    uv run --with mpmath python crates/spectrafit-models/tests/data/gen_irf_exp_reference.py [--dps N]
"""

from __future__ import annotations

import mpmath as mp
from reference_table import folder, write


def irf_exp(t, p):
    """The convolution of the Gaussian and the decay in closed form."""
    a, t0, sigma, tau = p
    u = t - t0
    decay = mp.exp(sigma**2 / (2 * tau**2) - u / tau)
    return a / 2 * decay * mp.erfc((sigma / tau - u / sigma) / mp.sqrt(2))


def check_by_quadrature():
    """The closed form is the convolution integral."""
    for u, sigma, tau in ((0.7, 0.4, 1.3), (-0.5, 0.6, 0.2), (3.0, 1.0, 5.0)):
        p = [mp.mpf(1), mp.mpf(0), mp.mpf(sigma), mp.mpf(tau)]
        t = mp.mpf(u)

        def integrand(s, t=t, p=p):
            return mp.npdf(t - s, 0, p[2]) * mp.exp(-s / p[3])

        near = [0, max(t, 0) + p[2], max(t, 0) + 5 * p[2], max(t, 0) + 40 * p[2]]
        assert abs(mp.quad(integrand, near) - irf_exp(t, p)) < mp.mpf(10) ** -25


def logspace(low, high, n):
    """``n`` powers of 10 with even exponents, as doubles."""
    return [10.0 ** (low + (high - low) * i / (n - 1)) for i in range(n)]


TIMES = logspace(-3, 3, 25)
SETS = [((1.0, 0.0, sigma, 1.0), TIMES) for sigma in logspace(-3, 2, 20)]
SETS += [(p, [-t for t in times]) for p, times in SETS]

if __name__ == "__main__":
    out = folder()
    mp.mp.dps = min(mp.mp.dps, 40)
    check_by_quadrature()
    write(out / "irf_exp_reference.csv", {"irf_exp": (irf_exp, SETS)})
