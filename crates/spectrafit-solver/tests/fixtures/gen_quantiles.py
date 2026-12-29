# /// script
# requires-python = ">=3.12"
# dependencies = ["mpmath"]
# ///
"""Write ``quantiles.csv``: quantiles of the t, F and chi-square distributions from mpmath.

    uv run --script crates/spectrafit-solver/tests/fixtures/gen_quantiles.py

Each quantile solves the equation for the upper tail at 40 digits, and the tail is then calculated
once more by numerical integration of the density, as a check that does not use the
incomplete gamma and beta functions.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import TYPE_CHECKING

from mpmath import betainc, exp, gammainc, inf, log, loggamma, mp, mpf, quad, sqrt

if TYPE_CHECKING:
    from collections.abc import Callable

type Curve = Callable[[mpf], mpf]

NUS = ("1", "2.5", "5", "30", "10000")
PS = ("0.6827", "0.95", "0.975", "0.999")


def f_upper(x: mpf, d1: mpf, d2: mpf) -> mpf:
    """The probability of an F variable above ``x``."""
    return betainc(d2 / 2, d1 / 2, 0, d2 / (d2 + d1 * x), regularized=True)


def chi2_upper(x: mpf, nu: mpf) -> mpf:
    """The probability of a chi-square variable above ``x``."""
    return gammainc(nu / 2, x / 2, inf, regularized=True)


def f_density(x: mpf, d1: mpf, d2: mpf) -> mpf:
    """The density of the F distribution."""
    a, b = d1 / 2, d2 / 2
    norm = loggamma(a + b) - loggamma(a) - loggamma(b)
    return exp(norm + a * log(d1 / d2) + (a - 1) * log(x) - (a + b) * log(1 + d1 * x / d2))


def chi2_density(x: mpf, nu: mpf) -> mpf:
    """The density of the chi-square distribution."""
    a = nu / 2
    return exp((a - 1) * log(x) - x / 2 - a * log(2) - loggamma(a))


def solve(upper: Curve, density: Curve, q: mpf, start: mpf, spread: mpf) -> mpf:
    """The root of ``upper(x) = q`` by Newton steps in ``log x`` for ``log upper``."""
    x = start
    for _ in range(60):
        tail = upper(x)
        step = log(tail / q) * tail / (x * density(x))
        x *= exp(step)
        if abs(step) < mpf(10) ** -20:
            break
    else:
        raise AssertionError((q, start))
    with mp.workdps(30):
        # Over log x, up to e^200 times the quantile: the slowest density falls as x^(-3/2).
        steps = [spread * k for k in range(41)]
        while steps[-1] < 200:
            steps.append(steps[-1] * 1.5)
        tail = quad(lambda s: density(exp(s)) * exp(s), [log(x) + step for step in steps])
        assert abs(tail / q - 1) < mpf(10) ** -18, (tail, q)
    return x


def chi2_quantile(q: mpf, nu: mpf) -> mpf:
    """The value a chi-square variable exceeds with probability ``q``."""
    spread = min(mpf(1), 2 / sqrt(nu))
    return solve(lambda x: chi2_upper(x, nu), lambda x: chi2_density(x, nu), q, nu, spread)


def f_quantile(q: mpf, d1: mpf, d2: mpf) -> mpf:
    """The value an F variable exceeds with probability ``q``."""
    spread = min(mpf(1), 2 / sqrt(d1), 2 / sqrt(d2))
    return solve(lambda x: f_upper(x, d1, d2), lambda x: f_density(x, d1, d2), q, mpf(1), spread)


def main() -> None:
    """Write the table next to this script."""
    mp.dps = 40
    rows = []
    for p in PS:
        # The double nearest to p, since that is what the function gets.
        q = 1 - mpf(float(p))
        for nu in NUS:
            rows.append(("chi2", p, nu, "", chi2_quantile(q, mpf(nu))))
            rows.append(("t", p, nu, "", sqrt(f_quantile(2 * q, mpf(1), mpf(nu)))))
            rows.extend(("f", p, nu, nu2, f_quantile(q, mpf(nu), mpf(nu2))) for nu2 in NUS)
    path = Path(__file__).with_name("quantiles.csv")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["distribution", "p", "nu", "nu2", "value"])
        for *key, value in sorted(rows, key=lambda row: row[0]):
            writer.writerow([*key, mp.nstr(value, 25)])


if __name__ == "__main__":
    main()
