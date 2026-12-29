r"""Generate the mpmath reference table for ``kernel_jacobian``.

Writes ``kernel_jacobian_reference.csv``: for each kind several parameter sets and
their points, each row holding $x$, the parameters, and
$\partial f / \partial p_j$ for every parameter. The kinds of ``KINDS`` have 41
points over $c \pm 8\sigma$ (over $[-5, 5]$ for the polynomial kinds). The kinds of
``PEAKS`` have points at $c + u\sigma$ with $|u|$ up to 40, at position 0 and 7100 with
widths down to $10^{-4}$ and 0.01; ``CURVES`` give their own points.

The derivatives are ``mpmath.diff`` of an mpmath transcription of each *value*
formula at 50 digits, rounded once to the nearest double, so they are independent
of the Rust derivative code. ``true_voigt`` uses
$w(z) = e^{-z^2}\,\mathrm{erfc}(-iz)$. No row of the main table sits on a kink
(``fraction`` in {0, 1}, ``gamma = 0``); the ``true_voigt`` scan and reach tables do
hold ``gamma = 0`` rows, with the one-sided derivative from the right in gamma.

Run from the repository root:

    uv run --with mpmath python crates/spectrafit-models/tests/data/gen_kernel_jacobian_reference.py [--dps N]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mpmath as mp
from gen_closed_form_reference import hill, logarithmic, sinusoid
from gen_exp_conv_reference import (
    exp_conv_exp,
    exp_conv_exp_step,
    exp_gaussian_left,
    exp_gaussian_step,
)
from gen_irf_exp_reference import irf_exp
from gen_pci_reference import pci_approx

HERE = Path(__file__).parent


def w(z):
    r"""Faddeeva function $w(z) = e^{-z^2}\,\mathrm{erfc}(-iz)$."""
    return mp.exp(-(z**2)) * mp.erfc(-1j * z)


def gaussian(x, p):
    """Gaussian peak value."""
    a, c, s = p
    return a * mp.exp(-((x - c) ** 2) / (2 * s**2))


def lorentzian(x, p):
    """Lorentzian peak value."""
    a, c, s = p
    return a / (1 + ((x - c) / s) ** 2)


def true_voigt(x, p):
    """True Voigt value, normalised to peak height ``amplitude``."""
    a, c, s, g = p
    inv = 1 / (s * mp.sqrt(2))
    return a * mp.re(w(mp.mpc((x - c) * inv, abs(g) * inv))) / mp.re(w(mp.mpc(0, abs(g) * inv)))


def pseudo_voigt(x, p):
    """Pseudo-Voigt value (fraction inside [0, 1])."""
    a, c, s, eta = p
    dx = x - c
    return a * (eta / (1 + dx**2 / s**2) + (1 - eta) * mp.exp(-(dx**2) / (2 * s**2)))


def linear(x, p):
    """Linear value."""
    return p[0] * x + p[1]


def constant(x, p):
    """Constant value."""
    return p[0] + 0 * x


def erfc_step(x, p):
    """Complementary-error-function step value."""
    a, c, s = p
    return a * mp.erfc((x - c) / (s * mp.sqrt(2))) / 2


def arctan_step(x, p):
    """Arctan step value."""
    a, c, s = p
    return a * (mp.mpf(1) / 2 + mp.atan((x - c) / s) / mp.pi)


def quadratic(x, p):
    """Quadratic value."""
    a, c, o = p
    return a * (x - c) ** 2 + o


def polynomial2(x, p):
    r"""$c_0 + c_1 u + c_2 u^2$ with $u = x - x_0$."""
    c0, c1, c2, x0 = p
    u = x - x0
    return c0 + c1 * u + c2 * u * u


KINDS = {
    "gaussian": (gaussian, [(1.0, 0.0, 0.5), (2.5, -1.2, 1.7), (0.3, 3.0, 0.08)]),
    "lorentzian": (lorentzian, [(1.0, 0.0, 0.5), (2.5, -1.2, 1.7), (0.3, 3.0, 0.08)]),
    "true_voigt": (
        true_voigt,
        [
            (1.0, 0.0, 0.5, 0.3),
            (2.5, -1.2, 1.7, 0.9),
            (1.5, 0.4, 0.3, -0.6),
            (1.0, 0.0, 0.2, 2.0),
        ],
    ),
    "pseudo_voigt": (
        pseudo_voigt,
        [(1.0, 0.0, 0.5, 0.3), (2.5, -1.2, 1.7, 0.75), (0.3, 3.0, 0.08, 0.5)],
    ),
    "linear": (linear, [(2.0, -1.0), (-0.5, 3.0), (1e-3, 10.0)]),
    "constant": (constant, [(1.0,), (-3.5,), (1e-4,)]),
    "erfc_step": (erfc_step, [(1.0, 0.0, 0.5), (2.5, -1.2, 1.7), (0.3, 3.0, 0.08)]),
    "arctan_step": (arctan_step, [(1.0, 0.0, 0.5), (2.5, -1.2, 1.7), (0.3, 3.0, 0.08)]),
    "quadratic": (quadratic, [(1.0, 0.0, 0.0), (2.5, -1.2, 0.3), (-0.3, 3.0, 5.0)]),
    "polynomial2": (
        polynomial2,
        [(1.0, 0.0, 0.0, 0.0), (2.5, -1.2, 0.3, 1.5), (-0.3, 3.0, 0.0, -4.0)],
    ),
}
POLY = {"linear", "constant", "quadratic", "polynomial2"}


def voigt(x, p):
    """Gaussian-Lorentzian mixture value, the fraction not limited."""
    return pseudo_voigt(x, p)


def tanh_step(x, p):
    """Hyperbolic-tangent step value."""
    a, c, s = p
    return a * (1 + mp.tanh((x - c) / s)) / 2


def fano(x, p):
    """Fano value."""
    a, c, g, q = p
    e = (x - c) / g
    return a * (q + e) ** 2 / (1 + e**2)


def skewed_gaussian(x, p):
    """Gaussian times an error-function skew."""
    a, c, s, g = p
    return gaussian(x, (a, c, s)) * mp.erfc(-g * (x - c) / (s * mp.sqrt(2)))


def doniach_sunjic(x, p):
    """Doniach-Sunjic value."""
    a, c, s, g = p
    u = (x - c) / s
    return a * mp.cos(mp.pi * g / 2 + (1 - g) * mp.atan(u)) / (1 + u**2) ** ((1 - g) / 2)


def moffat(x, p):
    """Moffat value."""
    a, c, s, b = p
    return a / (((x - c) / s) ** 2 + 1) ** b


def students_t(x, p):
    """Student-t value."""
    a, c, s, n = p
    return a / (1 + ((x - c) / s) ** 2 / n) ** ((n + 1) / 2)


def pearson7(x, p):
    """Pearson VII value."""
    a, c, s, m = p
    return a / (1 + ((x - c) / s) ** 2 * (mp.mpf(2) ** (1 / m) - 1)) ** m


def split_gaussian(x, p):
    """Gaussian with a width per side."""
    a, c, sl, sr = p
    return gaussian(x, (a, c, sl if x < c else sr))


def split_pearson7(x, p):
    """Pearson VII with a width and an exponent per side."""
    a, c, sl, sr, ml, mr = p
    return pearson7(x, (a, c, sl, ml) if x < c else (a, c, sr, mr))


def log_normal(x, p):
    """Log-normal value at positive x."""
    a, c, s = p
    return a * mp.exp(-(mp.log(x / c) ** 2) / (2 * s**2))


def breit_wigner(x, p):
    """Breit-Wigner-Fano value."""
    a, c, s, q = p
    return a * (q * s / 2 + x - c) ** 2 / ((s / 2) ** 2 + (x - c) ** 2)


def asym_ir(x, p):
    """Gaussian times a logistic sigmoid whose exponent is held at 50."""
    a, c, s, k = p
    return gaussian(x, (a, c, s)) / (1 + mp.exp(min(-k * (x - c), mp.mpf(50))))


def harmonic_ir(x, p):
    """Driven damped oscillator value."""
    a, c, s = p
    return a / ((c**2 - x**2) ** 2 + (s * x) ** 2)


def tauc(x, p):
    """Tauc value above the edge."""
    a, e, n = p
    return a * (x - e) ** n


def kww(x, p):
    """Stretched exponential value at positive x."""
    a, t, b = p
    return a * mp.exp(-((x / t) ** b))


def double_exponential(x, p):
    """Sum of two decays."""
    a1, l1, a2, l2 = p
    return a1 * mp.exp(-l1 * x) + a2 * mp.exp(-l2 * x)


def cauchy_dispersion(x, p):
    """Cauchy dispersion value at positive x."""
    a, b, c = p
    return a + b / x**2 + c / x**4


def saturating_exponential(x, p):
    """Saturating exponential value."""
    a, r = p
    return a * (1 - mp.exp(-r * x))


def power_saturation(x, p):
    """Power-law saturation value."""
    a, r = p
    return a * (1 - (1 + r * x / 2) ** -2)


def power_law_offset(x, p):
    """Power law with an offset."""
    a, o, s = p
    return a * (o + x) ** (-1 / s)


def mgh09_rational(x, p):
    """Kowalik-Osborne value."""
    a, n, d, c = p
    return a * (x**2 + n * x) / (x**2 + d * x + c)


def rational_cubic(x, p):
    """Cubic over cubic."""
    n = p[0] + p[1] * x + p[2] * x**2 + p[3] * x**3
    return n / (1 + p[4] * x + p[5] * x**2 + p[6] * x**3)


def generalised_logistic(x, p):
    """Richards curve."""
    a, b, r, s = p
    return a * (1 + mp.exp(b - r * x)) ** (-1 / s)


def exp_over_linear(x, p):
    """Decay over a line."""
    r, c, s = p
    return mp.exp(-r * x) / (c + s * x)


PEAKS = {
    "voigt": (voigt, lambda c, s: (2.5, c, s, 0.4)),
    "tanh_step": (tanh_step, lambda c, s: (2.5, c, s)),
    "fano": (fano, lambda c, s: (2.5, c, s, 1.7)),
    "skewed_gaussian": (skewed_gaussian, lambda c, s: (2.5, c, s, 1.5)),
    "doniach_sunjic": (doniach_sunjic, lambda c, s: (2.5, c, s, 0.15)),
    "moffat": (moffat, lambda c, s: (2.5, c, s, 1.5)),
    "students_t": (students_t, lambda c, s: (2.5, c, s, 3.0)),
    "pearson7": (pearson7, lambda c, s: (2.5, c, s, 1.8)),
    "split_gaussian": (split_gaussian, lambda c, s: (2.5, c, s, 1.4 * s)),
    "split_pearson7": (split_pearson7, lambda c, s: (2.5, c, s, 1.4 * s, 2.0, 3.0)),
    "breit_wigner": (breit_wigner, lambda c, s: (2.5, c, s, 1.7)),
    "asym_ir": (asym_ir, lambda c, s: (2.5, c, s, 0.9 / s)),
    "harmonic_ir": (harmonic_ir, lambda c, s: (2.5, c, s)),
}
LOCATIONS = ((0.0, 1.0), (0.0, 1e-4), (7100.0, 1.0), (7100.0, 0.01), (-3.0, 2.0))
REDUCED = (-40.0, -8.0, -3.0, -1.0, -0.3, 0.0, 0.3, 1.0, 3.0, 8.0, 40.0)
# One parameter at 0, on the points of position 0 and width 1.
PEAKS_AT_ZERO = {
    "voigt": [(2.5, 0.5, 1.0, 0.0)],
    "fano": [(2.5, 0.5, 1.0, 0.0)],
    "skewed_gaussian": [(2.5, 0.5, 1.0, 0.0)],
    "doniach_sunjic": [(2.5, 0.5, 1.0, 0.0)],
    "moffat": [(0.0, 0.5, 1.0, 1.5), (2.5, 0.5, 1.0, 0.0)],
    "students_t": [(0.0, 0.5, 1.0, 3.0)],
    "pearson7": [(0.0, 0.5, 1.0, 1.8)],
    "split_gaussian": [(0.0, 0.5, 1.0, 1.4)],
    "split_pearson7": [(0.0, 0.5, 1.0, 1.4, 2.0, 3.0)],
    "breit_wigner": [(2.5, 0.5, 1.0, 0.0)],
    "asym_ir": [(2.5, 0.5, 1.0, 0.0)],
    "harmonic_ir": [(0.0, 0.5, 1.0)],
}
POSITIVE = (1e-6, 0.1, 0.9, 1.1, 5.0, 300.0)
# Not on the onset, where the slope jumps. The rates are given in units of the inverse width.
DECAYS = [
    ((2.5, c, 0.8 / s, r / s), [c + u * s for u in REDUCED if u != 0.0])
    for c, s in LOCATIONS
    for r in (0.8, 0.3)
]
TAILS = [
    ((2.5, c, s, r / s), [c + u * s for u in REDUCED]) for c, s in LOCATIONS for r in (0.8, 9.0)
]
RESPONSES = [
    ((2.5, c, s, r * s), [c + u * s for u in REDUCED]) for c, s in LOCATIONS for r in (0.1, 1.7)
]
CURVES = {
    "log_normal": (
        log_normal,
        [((2.5, 1.5, 0.6), POSITIVE), ((0.0, 1.5, 0.6), POSITIVE)]
        + [
            ((2.5, 7100.0, s), [7100.0 * (1 + u * s) for u in (-0.9, -0.3, 0.0, 0.3, 1.0, 3.0)])
            for s in (1.0, 0.01)
        ],
    ),
    "tauc": (
        tauc,
        [
            ((2.5, c, n), [c + u * s for u in (0.3, 1.0, 3.0, 40.0)])
            for c, s in LOCATIONS
            for n in (0.5, 2.0)
        ]
        + [((2.5, 1.0, 0.0), (1.1, 2.0, 5.0)), ((0.0, 1.0, 0.5), (1.1, 2.0, 5.0))],
    ),
    "kww": (
        kww,
        [
            ((2.5, 1.3, 0.7), POSITIVE),
            ((0.0, 1.3, 0.7), POSITIVE),
            ((2.5, 1.3, 0.0), POSITIVE),
            ((2.5, 7100.0, 1.0), (1.0, 710.0, 7100.0, 71000.0)),
        ],
    ),
    "double_exponential": (
        double_exponential,
        [
            ((2.0, 0.5, 1.0, 1.5), (0.0, 0.3, 1.0, 5.0)),
            ((2.0, 0.0, 0.0, 1.5), (0.0, 0.3, 1.0, 5.0)),
        ],
    ),
    "cauchy_dispersion": (
        cauchy_dispersion,
        [((1.5, 0.3, 0.1), (0.2, 1.0, 2.0)), ((0.0, 0.3, 0.0), (0.2, 1.0, 2.0))],
    ),
    "saturating_exponential": (
        saturating_exponential,
        [
            ((3.0, 0.5), (0.0, 0.3, 1.0, 5.0, 40.0)),
            ((3.0, 0.0), (0.0, 0.3, 1.0, 5.0)),
            ((239.0, 5.5e-4), (77.6, 300.0, 760.0)),
        ],
    ),
    "power_saturation": (
        power_saturation,
        [((338.0, 3.9e-4), (0.0, 77.6, 300.0, 760.0)), ((3.0, 0.0), (0.0, 0.3, 1.0, 5.0))],
    ),
    "power_law_offset": (
        power_law_offset,
        [
            ((-2523.5, 46.74, 0.9322), (7.4, 20.0, 150.0, 265.0)),
            ((2.0, 0.0, 0.5), (0.5, 1.0, 20.0)),
        ],
    ),
    "mgh09_rational": (
        mgh09_rational,
        [
            ((0.1928, 0.1913, 0.1231, 0.1361), (0.0625, 0.25, 1.0, 4.0)),
            ((0.1928, 0.0, 0.0, 0.0), (0.0625, 1.0, 4.0)),
        ],
    ),
    "rational_cubic": (
        rational_cubic,
        [
            ((1.2, 0.3, 0.15, 0.02, 0.05, 0.02, 0.001), (-4.0, -1.0, 0.0, 3.0, 8.0)),
            (
                (
                    1.6745063063,
                    -0.13927397867,
                    2.5961181191e-3,
                    0.0,
                    -1.724181187e-3,
                    2.1664802578e-5,
                    0.0,
                ),
                (9.65, 50.0, 100.0, 371.3),
            ),
        ],
    ),
    "generalised_logistic": (
        generalised_logistic,
        [
            ((2.5, 1.2, 0.4, 1.4), (-4.0, 0.0, 3.0, 8.0)),
            ((699.6, 5.277, 0.7596, 1.279), (1.0, 5.0, 10.0, 15.0)),
            ((2.5, 0.0, 0.0, 1.4), (-4.0, 0.0, 3.0, 8.0)),
        ],
    ),
    "exp_over_linear": (
        exp_over_linear,
        [
            ((0.16657666537, 5.1653291286e-3, 1.2150007096e-2), (0.5, 1.0, 3.0, 6.0)),
            ((0.0, 5.0, 0.0), (0.5, 1.0, 3.0, 6.0)),
        ],
    ),
    "pci_approx": (
        pci_approx,
        [((2.5, c, s, a), [c + u * s for u in REDUCED]) for c, s in LOCATIONS for a in (0.0, -0.8)],
    ),
    "exp_conv_exp": (exp_conv_exp, DECAYS),
    "exp_conv_exp_step": (exp_conv_exp_step, DECAYS),
    "exp_gaussian_left": (exp_gaussian_left, TAILS),
    "irf_exp": (irf_exp, RESPONSES),
    "exp_gaussian_step": (exp_gaussian_step, TAILS),
    "hill": (
        hill,
        [((2.5, 1.45, n), (1e-3, 0.2, 1.45, 3.0, 1e3)) for n in (-2.0, 0.0, 0.5, 4.0)],
    ),
    "logarithmic": (
        logarithmic,
        [((2.5, 0.55), (0.0, 0.3, 2.0, 700.0)), ((0.0, 7100.0), (-7000.0, 0.0, 10.0))],
    ),
    "sinusoid": (
        sinusoid,
        [((1.2, 3.1, 0.4), (-2.0, 0.0, 0.7, 5.0)), ((1.2, 0.0, 0.4), (-2.0, 0.0, 5.0))],
    ),
}


def new_sets(kind):
    """The function and the ``(params, points)`` sets of a ``PEAKS`` or ``CURVES`` kind."""
    if kind in CURVES:
        return CURVES[kind]
    f, at = PEAKS[kind]
    sets = [(at(c, s), [c + u * s for u in REDUCED]) for c, s in LOCATIONS]
    sets += [(p, REDUCED) for p in PEAKS_AT_ZERO.get(kind, [])]
    if kind == "harmonic_ir":
        # The value has no finite limit where x and the center are both 0.
        sets = [(p, [x for x in xs if x != 0.0]) for p, xs in sets]
    return f, sets


def jacobian_row(f, x, p, right_at_zero=()):
    """Return the mpmath derivatives of ``f`` w.r.t. each parameter, as doubles.

    A parameter index in ``right_at_zero`` whose value is 0 gets the one-sided
    derivative from the right (``direction=1``), the branch ``true_voigt`` takes in
    ``gamma`` at ``gamma = 0``.
    """
    out = []
    for j in range(len(p)):

        def g(t, j=j):
            q = [mp.mpf(v) for v in p]
            q[j] = t
            return f(mp.mpf(x), q)

        right = j in right_at_zero and p[j] == 0
        out.append(float(mp.diff(g, mp.mpf(p[j]), direction=1 if right else 0)))
    return out


def points(kind, p):
    r"""41 evaluation points: $c \pm 8\sigma$, or $[-5, 5]$ for polynomial kinds."""
    if kind in POLY:
        return [-5.0 + 0.25 * i for i in range(41)]
    c, s = p[1], p[2]
    return [c + s * (-8.0 + 0.4 * i) for i in range(41)]


def fmt(vals, width=4):
    """Format a list of floats as round-trip CSV fields, padded to ``width``."""
    cells = [repr(float(v)) for v in vals] + [""] * (width - len(vals))
    return ",".join(cells)


MAX_PARAMS = 7
STRESS_SIGMA = 0.5
GAMMA_COL = (3,)
STRESS_REGIONS = {
    "ratio_20": 20.0,
    "ratio_1e2": 1e2,
    "ratio_1e3": 1e3,
    "ratio_1e4": 1e4,
    "imz_3.5": 3.5 * 2**0.5,
    "imz_5": 5.0 * 2**0.5,
    "imz_6.9": 6.9 * 2**0.5,
}
NEAR = (0.0, 1e-4, -1e-4, 1e-3, -1e-3)
WIDE = (0.5, -0.5, 2.0, -2.0, 8.0, -8.0)


def write_stress(out: str) -> None:
    r"""Write the true_voigt stress table.

    Regions are $\gamma/\sigma \in \{20, 10^2, 10^3, 10^4\}$ and
    $\mathrm{Im}\,z \in \{3.5, 5, 6.9\}$; ``near`` rows have
    $|x - c| \le 10^{-3}\sigma$, ``wide`` rows reach $8\sigma$.
    """
    sigma = STRESS_SIGMA
    lines = ["region,x,p0,p1,p2,p3,j0,j1,j2,j3"]
    for name, ratio in STRESS_REGIONS.items():
        p = (1.0, 0.0, sigma, ratio * sigma)
        for tag, offsets in (("near", NEAR), ("wide", WIDE)):
            lines.extend(
                f"{name}/{tag},{x!r},{fmt(p)},{fmt(jacobian_row(true_voigt, x, p))}"
                for x in (o * sigma for o in offsets)
            )
    Path(out).write_text("\n".join(lines) + "\n")


SCAN_OFFSETS = (0.0, 1e-4, 1e-3, 1e-2, 0.1, 0.5, 1.0, 2.0, 4.0, 8.0)


def write_scan(out: str) -> None:
    r"""Write the true_voigt validity scan.

    $\gamma/\sigma$ runs at 16 points per decade from $10^{-3}$ to 49, then 4 per
    decade to $10^4$.

    Each ratio gets points at $x - c = \pm\sigma \cdot \{0, 10^{-4}, \ldots, 8\}$,
    so a test can take the column maximum over the whole set. The ratios also hold 0
    (the right derivative in gamma), $10^{-12}$, $10^{-9}$, $10^{-6}$,
    $10^{-4}$ and exactly 4.
    """
    sigma = STRESS_SIGMA
    lines = ["ratio,x,p0,p1,p2,p3,j0,j1,j2,j3"]
    ratios = sorted(
        {0.0, 1e-12, 1e-9, 1e-6, 1e-4, 4.0}
        | {10 ** (k / 16) for k in range(-48, 28)}
        | {10 ** (k / 4) for k in range(8, 17)},
    )
    for ratio in ratios:
        p = (1.0, 0.0, sigma, ratio * sigma)
        offs = sorted({o for d in SCAN_OFFSETS for o in (d, -d)})
        lines.extend(
            f"{ratio!r},{x!r},{fmt(p)},{fmt(jacobian_row(true_voigt, x, p, GAMMA_COL))}"
            for x in (o * sigma for o in offs)
        )
    Path(out).write_text("\n".join(lines) + "\n")


REACH_RATIOS = (1e-3, 0.1, 1.0, 4.0)
FAR_9_40 = (9.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0, 40.0)
FAR_15_2000 = (15.0, 30.0, 100.0, 300.0, 1000.0, 2000.0)
CENTRE = (0.0, 1e-3, 0.1, 1.0)
REACH_SETS = {
    "far9_40": FAR_9_40,
    "far15_2000": FAR_15_2000,
    "centre_far9_40": CENTRE + FAR_9_40,
    "centre_far15_2000": CENTRE + FAR_15_2000,
    "within8": (*CENTRE, 2.0, 4.0, 6.0, 8.0),
    "near": (0.0, 1e-4, 1e-3, 1e-2),
    "reach0_5": (0.0, 1e-3, 0.1, 0.5),
    "reach1": CENTRE,
}


def write_reach(out: str) -> None:
    r"""Write the true_voigt reach table.

    For $\sigma \in \{0.5, -0.5\}$ and $\gamma/\sigma \in \{10^{-3}, 0.1, 1, 4\}$
    ($\gamma = |{\gamma/\sigma}|\,|\sigma|$) it holds point sets that start at 9
    sigma, at 15 sigma up to 2000 sigma, the centre plus those, sets within 8 sigma
    and sets that stay near the centre (reach 0.01, 0.5 and 1 sigma); every offset is used on both sides of the centre. Each row is labelled
    ``sigma/ratio/set`` so a test can take the column maximum per label.
    """
    lines = ["label,x,p0,p1,p2,p3,j0,j1,j2,j3"]
    for sigma in (0.5, -0.5):
        for ratio in REACH_RATIOS:
            p = (1.0, 0.0, sigma, ratio * abs(sigma))
            for name, offs in REACH_SETS.items():
                label = f"s{sigma!r}/g{ratio!r}/{name}"
                signed = sorted({o for d in offs for o in (d, -d)})
                lines.extend(
                    f"{label},{x!r},{fmt(p)},{fmt(jacobian_row(true_voigt, x, p, GAMMA_COL))}"
                    for x in (o * abs(sigma) for o in signed)
                )
    Path(out).write_text("\n".join(lines) + "\n")


def main() -> None:
    """Write the CSV."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--dps", type=int, default=50)
    ap.add_argument("--out", default=str(HERE / "kernel_jacobian_reference.csv"))
    ap.add_argument("--stress", help="write the true_voigt stress table to this path instead")
    ap.add_argument("--scan", help="write the true_voigt validity scan to this path instead")
    ap.add_argument("--reach", help="write the true_voigt reach table to this path instead")
    args = ap.parse_args()
    mp.mp.dps = args.dps
    if args.scan:
        write_scan(args.scan)
        return
    if args.reach:
        write_reach(args.reach)
        return
    if args.stress:
        write_stress(args.stress)
        return
    columns = [f"{letter}{j}" for letter in "pj" for j in range(MAX_PARAMS)]
    lines = [",".join(["kind", "set", "x", *columns])]
    table = {k: (f, [(p, points(k, p)) for p in sets]) for k, (f, sets) in KINDS.items()}
    table |= {k: new_sets(k) for k in (*PEAKS, *CURVES)}
    for kind, (f, sets) in table.items():
        for si, (p, xs) in enumerate(sets):
            lines.extend(
                f"{kind},{si},{x!r},{fmt(p, MAX_PARAMS)},{fmt(jacobian_row(f, x, p), MAX_PARAMS)}"
                for x in xs
            )
    Path(args.out).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
