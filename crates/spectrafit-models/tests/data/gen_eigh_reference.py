r"""Generate ``eigh_reference.json``: derivatives of spectra and level sums, to 50 digits.

Run by hand, not by the tests::

    uv run --with mpmath --with numpy python \
        crates/spectrafit-models/tests/data/gen_eigh_reference.py

No eigen-decomposition enters the derivatives. A spectrum of Lorentzians
$f(\lambda) = g^2 / ((x - \lambda)^2 + g^2)$ is $S = \mathrm{tr}(W F)$ with the matrix inverse
$F = g^2 M^{-1}$ and $M = (x - H)^2 + g^2$. Hence $dF = -g^2 M^{-1}\,dM\,M^{-1}$ with
$dM = -(x - H)\,dH - dH\,(x - H)$, at a degeneracy as anywhere else.

The derivative of the sum of a cluster is $\mathrm{tr}(P\,dH)$ with the projector $P$
onto its space. The projector is the Lagrange polynomial $\prod_j (H - \mu_j)/(\bar\lambda - \mu_j)$
over the eigenvalues $\mu_j$ of the other clusters, which are the only thing taken from
``mpmath.eighe``. It equals 1 to the relative width of the cluster, so level sums are given only for
clusters that are degenerate in the matrix as built, up to its rounding in ``float64``.

Every matrix is built in ``float64`` and written with the digits that give the same number
again, so the reference belongs to exactly the matrix the test decomposes.

Cases:

- ``generic``, ``twofold``, ``threefold``: random 5 x 5 matrices, the last two with a level of
  that degeneracy, along a random direction.
- ``moessbauer ...``: the 8 x 8 Hamiltonian $H_e \otimes 1 - 1 \otimes H_g$ of the 14.4 keV
  transition of $^{57}$Fe ($I = 3/2 \to 1/2$) in mm/s, whose eigenvalues are the line positions.
  Directions: field, quadrupole splitting, asymmetry. The observable is one circular polarisation;
  with all three the spectrum would be even in the field and its derivative at 0 zero.
- ``splitting ...``: a pair of levels of a 4 x 4 matrix, a given part of the norm apart, for
  the choice of the cluster bound.
"""

from __future__ import annotations

import json
from pathlib import Path

import mpmath as mp
import numpy as np

mp.mp.dps = 60
OUT = Path(__file__).with_name("eigh_reference.json")

# 57Fe: nuclear g factors of the ground and the excited state, and mu_N * c / E_gamma in
# (mm/s)/T with mu_N = 3.1524512e-8 eV/T and E_gamma = 14412.497 eV. mu_N and the speed of
# light are the CODATA values, rounded. The other values are those in common use for 57Fe; they
# only give the test matrices a realistic size, and no reference rests on their accuracy.
G_GROUND, G_EXCITED = 0.18088, -0.10327
MU_N = 3.1524512e-8 / 14412.497 * 2.99792458e11


def spin(two_i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""The matrices $I_x, I_y, I_z$ in the basis $m = I, I - 1, \dots$ of a spin."""
    i = two_i / 2
    m = i - np.arange(two_i + 1)
    up = np.diag(np.sqrt(i * (i + 1) - m[1:] * (m[1:] + 1)), 1)
    return (up + up.T) / 2 + 0j, (up - up.T) / 2j, np.diag(m) + 0j


def excited(field: float, splitting: float, eta: float) -> np.ndarray:
    """Zeeman term along a tilted field plus the quadrupole term, in mm/s."""
    ix, iy, iz = spin(3)
    tilt = 0.4
    along = np.cos(tilt) * iz + np.sin(tilt) * ix
    quad = 3 * iz @ iz - 3.75 * np.eye(4) + eta * (ix @ ix - iy @ iy)
    return -G_EXCITED * MU_N * field * along + splitting / 6 * quad


def ground(field: float) -> np.ndarray:
    """Zeeman term of the ground state."""
    ix, _, iz = spin(1)
    return -G_GROUND * MU_N * field * (np.cos(0.4) * iz + np.sin(0.4) * ix)


def hamiltonian(field: float, splitting: float, eta: float) -> np.ndarray:
    """Differences of the excited and the ground levels, in mm/s."""
    return np.kron(excited(field, splitting, eta), np.eye(2)) - np.kron(np.eye(4), ground(field).T)


def polarisation() -> np.ndarray:
    r"""The matrix $|t\rangle\langle t|$ of the M1 transitions with $m_e - m_g = 1$ (Clebsch-Gordan)."""
    t = np.zeros(8)
    t[0 * 2 + 0] = 1.0  # 3/2 <- 1/2
    t[1 * 2 + 1] = np.sqrt(1 / 3)  # 1/2 <- -1/2
    return np.outer(t, t) + 0j


def random_hermitian(rng: np.random.Generator, n: int) -> np.ndarray:
    """Hermitian matrix with normal entries."""
    z = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    return (z + z.conj().T) / 2


def with_levels(rng: np.random.Generator, levels: list[float]) -> np.ndarray:
    """Matrix with the given levels in a random basis."""
    n = len(levels)
    q, _ = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    h = (q * np.array(levels)) @ q.conj().T
    return (h + h.conj().T) / 2


def mpm(a: np.ndarray) -> mp.matrix:
    """The same doubles as an mpmath matrix."""
    return mp.matrix([[mp.mpc(z.real, z.imag) for z in row] for row in a])


def trace(a: mp.matrix, b: mp.matrix) -> mp.mpf:
    """Real part of the trace of a product."""
    n = a.rows
    return mp.fsum(a[i, j] * b[j, i] for i in range(n) for j in range(n)).real


def spectrum(h, w, directions, x: float, width: float) -> tuple[float, list[float]]:
    """Lorentzians over the levels and their derivatives, from a matrix inverse."""
    one, g2 = mp.eye(h.rows), mp.mpf(width) ** 2
    y = mp.mpf(x) * one - h
    inverse = (y * y + g2 * one) ** -1
    middle = inverse * w * inverse
    return float(g2 * trace(w, inverse)), [
        float(g2 * trace(middle, y * d + d * y)) for d in directions
    ]


def level_sums(h, directions, clusters: list[list[int]]) -> list[dict[str, object]]:
    """Sum over each cluster and its derivatives, from the projector on the cluster."""
    levels = [mp.re(v) for v in mp.eighe(h, eigvals_only=True)]
    out = []
    for c in clusters:
        mean = mp.fsum(levels[i] for i in c) / len(c)
        p = mp.eye(h.rows)
        for other in clusters:
            if other is not c:
                # One factor per level, so that a pair split by rounding is projected out too.
                for i in other:
                    p = p * (h - levels[i] * mp.eye(h.rows)) / (mean - levels[i])
        out.append(
            {
                "levels": [c[0], c[-1] + 1],
                "sum": float(mean * len(c)),
                "derivatives": [float(trace(p, d)) for d in directions],
            },
        )
    return out


def flat(a: np.ndarray) -> dict[str, list[list[float]]]:
    """Real and imaginary parts as rows."""
    a = np.asarray(a, dtype=complex) + 0.0
    return {"re": a.real.tolist(), "im": a.imag.tolist()}


def case(name, h, w, directions, x, width, clusters=None) -> dict[str, object]:
    """One entry of the table."""
    hm, wm, dm = mpm(h), mpm(w), [mpm(d) for d in directions]
    values = [spectrum(hm, wm, dm, float(v), width) for v in x]
    return {
        "name": name,
        "matrix": flat(h),
        "observable": flat(w),
        "directions": [flat(d) for d in directions],
        "x": [float(v) for v in x],
        "width": width,
        "spectrum": [v for v, _ in values],
        "derivatives": [[d[k] for _, d in values] for k in range(len(directions))],
        "clusters": level_sums(hm, dm, clusters) if clusters else [],
    }


def main() -> None:
    """Write the table."""
    rng = np.random.default_rng(20261223)
    cases = []
    x = np.linspace(-2.5, 4.5, 41)
    for name, levels, clusters in (
        ("twofold", [1.0, 1.0, 2.0, 3.0, -1.0], [[0], [1, 2], [3], [4]]),
        ("threefold", [1.0, 1.0, 1.0, 2.0, -0.5], [[0], [1, 2, 3], [4]]),
    ):
        h = with_levels(rng, levels)
        cases.append(
            case(name, h, random_hermitian(rng, 5), [random_hermitian(rng, 5)], x, 0.3, clusters),
        )
    h = random_hermitian(rng, 5)
    cases.append(
        case(
            "generic",
            h,
            random_hermitian(rng, 5),
            [random_hermitian(rng, 5)],
            x,
            0.3,
            [[0], [1], [2], [3], [4]],
        ),
    )
    x = np.linspace(-6.0, 6.0, 61)
    for name, field, splitting, eta in (
        ("moessbauer B=0 eta=0", 0.0, 1.2, 0.0),
        ("moessbauer B=0 eta=0.4", 0.0, 1.2, 0.4),
        ("moessbauer B=5 eta=0.4", 5.0, 1.2, 0.4),
    ):
        base = hamiltonian(field, splitting, eta)
        # H is linear in the field and, at a given eta, in the splitting; and linear in eta.
        directions = [
            hamiltonian(1.0, 0.0, 0.0),
            hamiltonian(0.0, 1.0, eta),
            hamiltonian(0.0, splitting, 1.0) - hamiltonian(0.0, splitting, 0.0),
        ]
        clusters = [[0, 1, 2, 3], [4, 5, 6, 7]] if field == 0.0 else [[i] for i in range(8)]
        cases.append(case(name, base, polarisation(), directions, x, 0.097, clusters))
    norm_of = [1.0, 1.0, 2.0, -1.0]
    w, d = random_hermitian(rng, 4), random_hermitian(rng, 4)
    seed = int(rng.integers(2**31))
    for k in range(-26, -7):
        gap = 10.0 ** (k / 2)
        levels = [1.0, 1.0 + gap * float(np.linalg.norm(norm_of)), 2.0, -1.0]
        h = with_levels(np.random.default_rng(seed), levels)
        near = 1.0 + 0.01 * np.linspace(-3.0, 3.0, 13)
        cases.append(case(f"splitting {gap:.1e}", h, w, [d], near, 0.008))
    OUT.write_text(json.dumps({"cases": cases}) + "\n", encoding="utf-8")
    print(len(cases), "cases,", OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
