r"""Generate the mpmath reference table for the true Voigt profile in its wings.

``true_voigt_wings.csv`` holds value and derivatives of

$$
A \, \frac{\mathrm{Re}\,w\left(\frac{(x - c) + i\gamma}{\sigma\sqrt 2}\right)}
{\mathrm{Re}\,w\left(\frac{i\gamma}{\sigma\sqrt 2}\right)},
\qquad w(z) = e^{-z^2}\,\mathrm{erfc}(-iz),
$$

at 50 digits, for $\gamma/\sigma$ of 0.1 and 1. The points of a set are $\pm 10$, $\pm 30$ and $\pm 100$
widths $\sigma$ from the centre, then every 2.5 widths from $-50$ to $50$.

Run from the repository root:

    uv run --with mpmath python crates/spectrafit-models/tests/data/gen_true_voigt_wings.py [--dps N]
"""

from __future__ import annotations

import mpmath as mp
from reference_table import folder, write


def true_voigt(x, p):
    """The profile through the complementary error function of a complex number."""
    a, c, sigma, gamma = p
    scale = sigma * mp.sqrt(2)

    def re_w(z):
        return mp.re(mp.exp(-z * z) * mp.erfc(-1j * z))

    return a * re_w(((x - c) + 1j * gamma) / scale) / re_w(1j * gamma / scale)


def check_by_quadrature():
    """The closed form is the convolution of a Gaussian and a Lorentzian, over its value at the centre."""
    sigma = mp.mpf("0.5")
    for steps, ratio in ((10, "0.1"), (30, "1"), (100, "0.1")):
        gamma = sigma * mp.mpf(ratio)

        def convolution(x, gamma=gamma):
            def integrand(s):
                return mp.npdf(s, 0, sigma) * gamma / mp.pi / ((x - s) ** 2 + gamma**2)

            return mp.quad(integrand, [sigma * k for k in range(-24, 25)])

        x = steps * sigma
        exact = true_voigt(x, [mp.mpf(1), mp.mpf(0), sigma, gamma])
        assert abs(convolution(x) / convolution(mp.mpf(0)) / exact - 1) < mp.mpf(10) ** -20


CENTER, SIGMA = 0.3, 0.5
STEPS = [s * k for k in (10, 30, 100) for s in (-1, 1)] + [-50 + 2.5 * k for k in range(41)]
POINTS = [CENTER + k * SIGMA for k in STEPS]
SETS = [((2.0, CENTER, SIGMA, ratio * SIGMA), POINTS) for ratio in (0.1, 1.0)]

if __name__ == "__main__":
    out = folder()
    check_by_quadrature()
    write(out / "true_voigt_wings.csv", {"true_voigt": (true_voigt, SETS)})
