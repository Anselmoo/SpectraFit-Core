r"""Generate the reference table for Robertson's stiff chemical kinetics problem.

Writes ``robertson_reference.csv`` next to this script. The problem is

$$
\dot y_1 = -k_1 y_1 + k_3 y_2 y_3, \quad
\dot y_2 = k_1 y_1 - k_3 y_2 y_3 - k_2 y_2^2, \quad
\dot y_3 = k_2 y_2^2
$$

with $k_1 = 0.04$, $k_2 = 3 \cdot 10^7$, $k_3 = 10^4$ and $y(0) = (1, 0, 0)$. Each row
holds a time $t$, the three concentrations and the nine derivatives
$\partial y_i / \partial k_j$. The times are three per decade from 0.4 to $4 \cdot 10^5$.

Nothing here comes from the Rust code. The concentrations are solved with three
independent SciPy programs (``Radau``, ``BDF``, ``LSODA``) and the script stops unless
every pair agrees within a relative $10^{-10}$ per species and time. The derivatives come
from the variational equations, solved together with the concentrations by ``Radau`` and
by ``LSODA``, which must agree within a relative $10^{-8}$. The table holds the ``Radau``
values. As a last check, all values at $t = 0.4 \cdot 10^n$ are compared with the five
digits printed by the CVODES example ``cvsRoberts_FSA_dns`` (SUNDIALS, file
``examples/cvodes/serial/cvsRoberts_FSA_dns_-sensi_sim_t.out``; BSD-3-Clause, copyright
Lawrence Livermore National Security, Southern Methodist University and others; the text
of the licence is in ``SUNDIALS.LICENSE`` beside this file).

$y_2$ falls to $2 \cdot 10^{-8}$, so the absolute tolerance is set per species.

Run from the repository root:

    uv run --no-project --with scipy python crates/spectrafit-ode/tests/data/gen_robertson.py
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

OUT = Path(__file__).with_name("robertson_reference.csv")
RATES = np.array([0.04, 3.0e7, 1.0e4])
TIMES = np.array([m * 10.0**n for n in range(-1, 6) for m in (4.0, 8.0, 20.0)][:-2])
AGREEMENT = 1e-10
SENSITIVITY_AGREEMENT = 1e-8
RTOL = 3e-14
# The joint system of twelve equations is expensive at the tolerance above.
JOINT_RTOL = {"Radau": 1e-10, "LSODA": 1e-12}
ATOL = np.array([1e-17, 1e-22, 1e-17])

# Printed output of the CVODES example (simultaneous method, full error control):
# the concentrations, then the derivatives by k1, k2 and k3, one line each.
PUBLISHED = {
    0.4: (
        9.8517e-01,
        3.3864e-05,
        1.4794e-02,
        -3.5595e-01,
        3.9025e-04,
        3.5556e-01,
        -1.5833e-11,
        -5.2900e-13,
        1.6362e-11,
        9.5431e-08,
        -2.1309e-10,
        -9.5218e-08,
    ),
    4.0: (
        9.0552e-01,
        2.2405e-05,
        9.4459e-02,
        -1.8761e00,
        1.7922e-04,
        1.8759e00,
        -4.9334e-10,
        -2.7626e-13,
        4.9362e-10,
        2.9614e-06,
        -5.8305e-10,
        -2.9608e-06,
    ),
    40.0: (
        7.1583e-01,
        9.1856e-06,
        2.8416e-01,
        -4.2475e00,
        4.5913e-05,
        4.2475e00,
        -2.2883e-09,
        -1.1380e-13,
        2.2884e-09,
        1.3731e-05,
        -2.3573e-10,
        -1.3730e-05,
    ),
    400.0: (
        4.5052e-01,
        3.2229e-06,
        5.4947e-01,
        -5.9584e00,
        3.5431e-06,
        5.9584e00,
        -3.7896e-09,
        -4.9948e-14,
        3.7897e-09,
        2.2738e-05,
        -2.2605e-11,
        -2.2738e-05,
    ),
    4000.0: (
        1.8320e-01,
        8.9423e-07,
        8.1680e-01,
        -4.7501e00,
        -5.9938e-06,
        4.7501e00,
        -3.1348e-09,
        -1.8758e-14,
        3.1348e-09,
        1.8809e-05,
        2.3126e-11,
        -1.8809e-05,
    ),
    40000.0: (
        3.8977e-02,
        1.6215e-07,
        9.6102e-01,
        -1.5748e00,
        -2.7619e-06,
        1.5748e00,
        -1.0478e-09,
        -4.5362e-15,
        1.0478e-09,
        6.2870e-06,
        1.1002e-11,
        -6.2870e-06,
    ),
    400000.0: (
        4.9394e-03,
        1.9854e-08,
        9.9506e-01,
        -2.3640e-01,
        -4.5856e-07,
        2.3640e-01,
        -1.5753e-10,
        -6.3637e-16,
        1.5753e-10,
        9.4530e-07,
        1.8331e-12,
        -9.4530e-07,
    ),
}
# The printed numbers carry the error of that run (relative tolerance 1e-4).
PUBLISHED_AGREEMENT = 1e-3


def rhs(_t: float, y: np.ndarray) -> np.ndarray:
    """Right-hand side of the three rate equations."""
    k1, k2, k3 = RATES
    fast = k3 * y[1] * y[2]
    slow = k2 * y[1] * y[1]
    return np.array([-k1 * y[0] + fast, k1 * y[0] - fast - slow, slow])


def jacobian(_t: float, y: np.ndarray) -> np.ndarray:
    r"""$\partial f / \partial y$."""
    k1, k2, k3 = RATES
    return np.array(
        [
            [-k1, k3 * y[2], k3 * y[1]],
            [k1, -k3 * y[2] - 2.0 * k2 * y[1], -k3 * y[1]],
            [0.0, 2.0 * k2 * y[1], 0.0],
        ],
    )


def rate_jacobian(y: np.ndarray) -> np.ndarray:
    r"""$\partial f / \partial k_j \cdot k_j$, one column per rate."""
    k1, k2, k3 = RATES
    return np.array(
        [
            [-k1 * y[0], 0.0, k3 * y[1] * y[2]],
            [k1 * y[0], -k2 * y[1] ** 2, -k3 * y[1] * y[2]],
            [0.0, k2 * y[1] ** 2, 0.0],
        ],
    )


def augmented_rhs(t: float, z: np.ndarray) -> np.ndarray:
    r"""Concentrations and $s_j = k_j\,\partial y/\partial k_j$ in one vector."""
    y, s = z[:3], z[3:].reshape(3, 3)
    ds = s @ jacobian(t, y).T + rate_jacobian(y).T
    return np.concatenate([rhs(t, y), ds.ravel()])


def augmented_jacobian(t: float, z: np.ndarray) -> np.ndarray:
    """Exact Jacobian of ``augmented_rhs``."""
    y, s = z[:3], z[3:].reshape(3, 3)
    k1, k2, k3 = RATES
    j = jacobian(t, y)
    full = np.zeros((12, 12))
    full[:3, :3] = j
    source = np.zeros((3, 3, 3))  # d(rate_jacobian[:, j])/dy
    fast = np.array([0.0, k3 * y[2], k3 * y[1]])
    slow = np.array([0.0, 2.0 * k2 * y[1], 0.0])
    source[0, 0, 0], source[0, 1, 0] = -k1, k1
    source[1, 1], source[1, 2] = -slow, slow
    source[2, 0], source[2, 1] = fast, -fast
    for n in range(3):
        block = slice(3 + 3 * n, 6 + 3 * n)
        full[block, block] = j
        _, s2, s3 = s[n]
        d_fast = k3 * np.array([0.0, s3, s2])
        d_slow = 2.0 * k2 * np.array([0.0, s2, 0.0])
        full[block, :3] = source[n] + np.array([d_fast, -d_fast - d_slow, d_slow])
    return full


def concentrations(method: str) -> np.ndarray:
    """The three concentrations at ``TIMES``, one row per time."""
    done = solve_ivp(
        rhs,
        (0.0, TIMES[-1]),
        [1.0, 0.0, 0.0],
        method=method,
        t_eval=TIMES,
        rtol=RTOL,
        atol=ATOL,
        jac=jacobian,
    )
    assert done.success, (method, done.message)
    return done.y.T


def with_derivatives(method: str) -> np.ndarray:
    r"""Concentrations, then $\partial y_i/\partial k_j$ ordered by rate, then species."""
    done = solve_ivp(
        augmented_rhs,
        (0.0, TIMES[-1]),
        [1.0] + [0.0] * 11,
        method=method,
        t_eval=TIMES,
        rtol=JOINT_RTOL[method],
        atol=np.tile(ATOL, 4),
        jac=augmented_jacobian,
    )
    assert done.success, (method, done.message)
    z = done.y.T
    z[:, 3:] /= np.repeat(RATES, 3)
    return z


def largest_difference(a: np.ndarray, b: np.ndarray) -> float:
    """Largest relative difference over all entries."""
    return float(np.max(np.abs(a - b) / np.abs(b)))


def main() -> None:
    """Solve, compare the programs with each other, write the table."""
    solved = {method: concentrations(method) for method in ("Radau", "BDF", "LSODA")}
    for a, b in combinations(solved, 2):
        difference = largest_difference(solved[a], solved[b])
        print(f"{a} against {b}: {difference:.2e}")
        assert difference <= AGREEMENT, (a, b, difference)

    table = solved["Radau"]
    joint, other = with_derivatives("Radau"), with_derivatives("LSODA")
    difference = largest_difference(joint[:, :3], table)
    print(f"concentrations of the joint system: {difference:.2e}")
    assert difference <= SENSITIVITY_AGREEMENT, difference
    difference = largest_difference(joint[:, 3:], other[:, 3:])
    print(f"derivatives, Radau against LSODA: {difference:.2e}")
    assert difference <= SENSITIVITY_AGREEMENT, difference

    for t, printed in PUBLISHED.items():
        n = np.argmin(np.abs(TIMES - t))
        row = np.concatenate([table[n], joint[n, 3:]])
        difference = largest_difference(row, np.array(printed))
        print(f"published values at t = {t:g}: {difference:.1e}")
        assert difference <= PUBLISHED_AGREEMENT, (t, difference)

    names = [f"dy{i}_dk{j}" for j in (1, 2, 3) for i in (1, 2, 3)]
    lines = [",".join(["t", "y1", "y2", "y3", *names])]
    for t, y, z in zip(TIMES, table, joint, strict=True):
        lines.append(",".join(f"{float(v)!r}" for v in (t, *y, *z[3:])))
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(TIMES)} rows written to {OUT}")


if __name__ == "__main__":
    main()
