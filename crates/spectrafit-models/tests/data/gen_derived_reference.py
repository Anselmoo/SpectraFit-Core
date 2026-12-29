# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0"]
# ///
"""Generate ``derived_reference.csv``: height, area and FWHM of four peak kernels.

Reference values for ``tests/derived_closed_forms.rs`` (crate ``spectrafit-models``),
computed with mpmath at 50 significant digits from the kernel definitions alone,
not from the closed forms under test:

* height: the kernel evaluated at ``x = center``;
* area: ``mpmath.quad`` of the kernel over the real line (for ``true_voigt`` the
  closed form ``A sigma sqrt(2 pi) / Re w(i y)`` is written, after it is asserted
  against ``mpmath.quad`` to a relative 1e-10 for ``gamma/sigma`` in
  ``{1e-3, 1, 1e3}``);
* FWHM: twice the root ``u > 0`` of ``f(center + u) = f(center) / 2`` found by
  ``mpmath.findroot``;
* gradients: ``mpmath.diff`` of each of the three functions above with respect to
  every kernel parameter.

The kernels are the ones implemented in the crate: ``pseudo_voigt`` shares one
width parameter between its Gaussian ``exp(-x^2 / (2 s^2))`` and Lorentzian
``1 / (1 + x^2 / s^2)`` and clamps its fraction to ``[0, 1]``; ``true_voigt`` is
``A Re w(z) / Re w(z0)`` with ``z = ((x - c) + i |gamma|) / (s sqrt 2)``.

Run (from the repository root)::

    uv run --script crates/spectrafit-models/tests/data/gen_derived_reference.py
"""

from __future__ import annotations

import csv
from collections.abc import Callable
from pathlib import Path

import mpmath as mp

mp.mp.dps = 50

OUT = Path(__file__).with_name("derived_reference.csv")

Kernel = Callable[[mp.mpf, list[mp.mpf]], mp.mpf]


def gaussian(x: mp.mpf, p: list[mp.mpf]) -> mp.mpf:
    """Gaussian kernel ``A exp(-(x - c)^2 / (2 s^2))``."""
    a, c, s = p
    return a * mp.exp(-((x - c) ** 2) / (2 * s * s))


def lorentzian(x: mp.mpf, p: list[mp.mpf]) -> mp.mpf:
    """Lorentzian kernel ``A / (1 + ((x - c) / s)^2)``."""
    a, c, s = p
    return a / (1 + ((x - c) / s) ** 2)


def pseudo_voigt(x: mp.mpf, p: list[mp.mpf]) -> mp.mpf:
    """Pseudo-Voigt kernel with one width ``s`` and the fraction clamped to ``[0, 1]``."""
    a, c, s, raw = p
    eta = min(max(raw, mp.mpf(0)), mp.mpf(1))
    d2 = (x - c) ** 2
    return a * (eta / (1 + d2 / (s * s)) + (1 - eta) * mp.exp(-d2 / (2 * s * s)))


def re_w(z: mp.mpc) -> mp.mpf:
    """Real part of the Faddeeva function ``w(z) = exp(-z^2) erfc(-i z)``, ``Im z >= 0``.

    For ``|z| <= 40`` from the definition, with the working precision raised by the
    ``exp(Re(z)^2)`` cancellation between the two factors. Farther out from the
    asymptotic series ``w(z) ~ i / (sqrt(pi) z) sum_n (2n-1)!! / (2 z^2)^n`` of the
    upper half-plane, summed while its terms decrease (at ``|z| > 40`` the first
    omitted term is far below the working precision).
    """
    if abs(z) <= 40:
        with mp.workdps(mp.mp.dps + int(mp.re(z) ** 2 / 2.3) + 20):
            return +mp.re(mp.exp(-(z * z)) * mp.erfc(-1j * z))
    inv2 = 1 / (2 * z * z)
    total = mp.mpc(1)
    term = mp.mpc(1)
    n = 1
    while True:
        nxt = term * (2 * n - 1) * inv2
        if abs(nxt) >= abs(term) or abs(nxt) < mp.mpf(10) ** (-(mp.mp.dps + 10)):
            break
        total += nxt
        term = nxt
        n += 1
    return mp.re(1j / (mp.sqrt(mp.pi) * z) * total)


def true_voigt(x: mp.mpf, p: list[mp.mpf]) -> mp.mpf:
    """True Voigt kernel ``A Re w(z) / Re w(z0)`` with peak height ``A``."""
    a, c, s, g = p
    k = 1 / (s * mp.sqrt(2))
    return a * re_w(mp.mpc((x - c) * k, abs(g) * k)) / re_w(mp.mpc(0, abs(g) * k))


KERNELS: dict[str, Kernel] = {
    "gaussian": gaussian,
    "lorentzian": lorentzian,
    "pseudo_voigt": pseudo_voigt,
    "true_voigt": true_voigt,
}

# Five parameter sets per kernel, in kernel order. The true_voigt sets include
# gamma/sigma = 1e-3, 1 and 1e3.
PARAMS: dict[str, list[list[str]]] = {
    "gaussian": [
        ["1", "0", "1"],
        ["3.5", "-1.25", "0.4"],
        ["0.02", "100", "7.5"],
        ["1200", "2", "0.003"],
        ["-2", "0.5", "1.75"],
    ],
    "lorentzian": [
        ["1", "0", "1"],
        ["3.5", "-1.25", "0.4"],
        ["0.02", "100", "7.5"],
        ["1200", "2", "0.003"],
        ["-2", "0.5", "1.75"],
    ],
    "pseudo_voigt": [
        ["1", "0", "1", "0.5"],
        ["3.5", "-1.25", "0.4", "0.1"],
        ["0.02", "100", "7.5", "0.9"],
        ["1200", "2", "0.003", "0.33"],
        ["2", "0.5", "1.75", "0.75"],
    ],
    "true_voigt": [
        ["1", "0", "1", "0.001"],
        ["3.5", "-1.25", "0.4", "0.4"],
        ["0.02", "100", "0.01", "10"],
        ["1200", "2", "0.3", "0.05"],
        ["2", "0.5", "1.75", "2.5"],
    ],
}


def height(f: Kernel, p: list[mp.mpf]) -> mp.mpf:
    """Kernel value at its centre."""
    return f(p[1], p)


def area_quad(f: Kernel, p: list[mp.mpf]) -> mp.mpf:
    """Area by ``mpmath.quad`` over the real line, split at the centre."""
    c = p[1]
    return mp.quad(lambda x: f(x, p), [-mp.inf, c, mp.inf])


def true_voigt_area(p: list[mp.mpf]) -> mp.mpf:
    """Closed-form true-Voigt area ``A s sqrt(2 pi) / Re w(i y)``."""
    a, _, s, g = p
    y = abs(g) / (s * mp.sqrt(2))
    return a * s * mp.sqrt(2 * mp.pi) / re_w(mp.mpc(0, y))


def fwhm(f: Kernel, p: list[mp.mpf]) -> mp.mpf:
    """Full width at half maximum by a root search on the normalised half maximum."""
    c, s = p[1], abs(p[2])
    half = f(c, p) / 2

    def g(u: mp.mpf) -> mp.mpf:
        # Normalised by the half height, so the sign does not depend on sign(A).
        return f(c + u, p) / half - 1

    # Bracket: the half width lies between the Lorentzian and Gaussian HWHM of
    # the width parameters involved; widen until the sign changes.
    lo, hi = s * mp.mpf("0.01"), s
    while g(hi) > 0:
        hi *= 2
    while g(lo) < 0:
        lo /= 2
    u = mp.findroot(g, (lo, hi), solver="anderson")
    return 2 * u


def quantity(kernel: str, name: str) -> Callable[[list[mp.mpf]], mp.mpf]:
    """The reference function of one quantity of one kernel."""
    f = KERNELS[kernel]
    if name == "height":
        return lambda p: height(f, p)
    if name == "area":
        if kernel == "true_voigt":
            return true_voigt_area
        return lambda p: area_quad(f, p)
    return lambda p: fwhm(f, p)


def gradient(q: Callable[[list[mp.mpf]], mp.mpf], p: list[mp.mpf]) -> list[mp.mpf]:
    """Gradient of ``q`` at ``p`` by ``mpmath.diff`` in each parameter."""
    out = []
    for i in range(len(p)):

        def partial(t: mp.mpf, i: int = i) -> mp.mpf:
            pp = list(p)
            pp[i] = t
            return q(pp)

        out.append(mp.diff(partial, p[i]))
    return out


def check_true_voigt_area() -> None:
    """The written true_voigt area equals mpmath.quad to 1e-10 at three ratios."""
    for ratio in ("1e-3", "1", "1e3"):
        s = mp.mpf("0.7")
        p = [mp.mpf("1.3"), mp.mpf("0.2"), s, s * mp.mpf(ratio)]
        closed = true_voigt_area(p)
        numeric = area_quad(true_voigt, p)
        err = abs(closed - numeric) / abs(numeric)
        print(
            f"true_voigt area gamma/sigma={ratio}: closed={mp.nstr(closed, 20)} quad={mp.nstr(numeric, 20)} rel={mp.nstr(err, 3)}",
        )
        assert err <= mp.mpf("1e-10"), f"true_voigt area off by {err} at gamma/sigma={ratio}"


def main() -> None:
    """Check the true-Voigt area, then write the CSV."""
    check_true_voigt_area()
    rows = []
    for kernel, sets in PARAMS.items():
        for raw in sets:
            p = [mp.mpf(v) for v in raw]
            for name in ("area", "fwhm", "height"):
                q = quantity(kernel, name)
                value = q(p)
                grad = gradient(q, p)
                rows.append(
                    [
                        kernel,
                        name,
                        ";".join(raw),
                        mp.nstr(value, 25),
                        ";".join(mp.nstr(g, 25) for g in grad),
                    ],
                )
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["kernel", "quantity", "params", "value", "gradient"])
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {OUT}")


if __name__ == "__main__":
    main()
