r"""Generate the mpmath reference tables for ``pci_approx``.

``pci_reference.csv`` holds value and derivatives of

$$
f(x) = \frac{A}{\sigma}\,\frac{S}{\sinh(\pi S)}\,\frac{e^{2 S \arctan u}}{1 + u^2},
\qquad u = \frac{x - c}{\sigma},
$$

for six parameter sets with 41 points each, among them $S = 0$, where $S/\sinh(\pi S) = 1/\pi$.
``pci_area.csv`` holds $\int f\,dx$ for $A = 1$ by ``mpmath.quad`` over the real line.

Run from the repository root:

    uv run --with mpmath python crates/spectrafit-models/tests/data/gen_pci_reference.py [--dps N]
"""

from __future__ import annotations

import mpmath as mp
from reference_table import folder, write

SETS = (
    (1.0, 0.0, 0.5, 0.8),
    (2.5, -1.2, 1.7, -1.2),
    (1.5, 0.4, 0.3, 0.0),
    (2.5, 7100.0, 0.01, 2.0),
    (1.0, 0.0, 1.0, 1e-3),
    (0.7, 3.0, 0.08, -0.1),
)
OFFSETS = tuple(-8.05 + 0.4 * i for i in range(41))
AREA_ASYMMETRIES = (-1.2, 0.0, 0.8, 2.0)


def pci_approx(x, p):
    """Lorentzian of area ``amplitude``, made asymmetric."""
    a, c, sigma, s = p
    u = (x - c) / sigma
    norm = 1 / mp.pi if s == 0 else s / mp.sinh(mp.pi * s)
    return a / sigma * norm * mp.exp(2 * s * mp.atan(u)) / (1 + u**2)


def area(s):
    r"""The integral over the real line for area 1, centre 0.3 and width 0.7.

    The substitution $x = c + \sigma \tan t$ gives a smooth integrand on a finite interval.
    """
    p = [mp.mpf(1), mp.mpf(3) / 10, mp.mpf(7) / 10, mp.mpf(s)]
    half = mp.pi / 2

    def integrand(t):
        return pci_approx(p[1] + p[2] * mp.tan(t), p) * p[2] / mp.cos(t) ** 2

    return mp.quad(integrand, [-half, -1, 0, 1, half])


def main() -> None:
    """Write both tables."""
    out = folder()
    sets = [(p, [p[1] + u * p[2] for u in OFFSETS]) for p in SETS]
    write(out / "pci_reference.csv", {"pci_approx": (pci_approx, sets)})
    areas = [f"{s!r},{float(area(s))!r}" for s in AREA_ASYMMETRIES]
    (out / "pci_area.csv").write_text("\n".join(["asymmetry,area", *areas]) + "\n")


if __name__ == "__main__":
    main()
