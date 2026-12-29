---
icon: lucide/grid-3x3
description: Eigen-decomposition of a Hermitian matrix with derivatives that hold where levels coincide, and the choice of the bound for a cluster of levels.
tags:
  - Python
---

# Python: eigen-decomposition

A spectrum whose line positions are the eigenvalues of a Hermitian matrix, such as the transitions
of a nuclear or an electronic spin Hamiltonian, needs the derivatives of the
eigenvalues for a fit. They do not all exist: where two levels meet, each of them has a kink, and the
eigenvectors are an arbitrary basis. `spectrafit_core.eigen` therefore gives derivatives only for what
stays smooth, the sum over a cluster of close levels and the spectrum as a whole.

```python
import numpy as np
from spectrafit_core.eigen import eigh, line_spectrum

h = np.diag([1.0, 1.0, 3.0])   # a twofold level
dh = np.diag([1.0, -1.0, 0.0])  # it splits along this direction

eigh(h, [dh]).cluster_sum_derivatives  # [[0.0, 0.0]]: the levels move apart, their sum stays

w = np.diag([1.0, 0.0, 1.0])
line_spectrum(h, w, np.linspace(0.0, 4.0, 81), width=0.2, directions=[dh]).derivatives
```

::: spectrafit_core.eigen

## Which levels form a cluster

Let $f(z)$ be the line shape and $g_x(t) = f(x - t)$ its value at the point $x$ for a level at $t$. For two levels
$a$ and $b$ of different clusters the derivative of a spectrum contains the quotient $(g_x(a) - g_x(b))/(a - b)$, which
loses digits as they come close. Inside of a cluster the derivative $g_x'(m) = -f'(x - m)$ at the middle $m$ of the two
takes its place, which is off by the curvature of the line. The bound between the two
is `EighOptions.cluster_tau_rel` times the Frobenius norm of the matrix.

The table gives the largest relative error of the derivative over 19 matrices with a pair of levels
$10^{-13}$ to $10^{-4}$ of the norm apart, against 50-digit values. The lines are
Lorentzians with a half width of 0.003 of the norm.

| `cluster_tau_rel` | Largest error | Decided by |
|---|---|---|
| $10^{-12}$ | $6.6 \times 10^{-8}$ | rounding |
| $10^{-10}$ | $5.7 \times 10^{-10}$ | rounding |
| $10^{-8}$ (default) | $1.1 \times 10^{-11}$ | both |
| $10^{-6}$ | $1.1 \times 10^{-8}$ | curvature of the line |
| $10^{-4}$ | $1.1 \times 10^{-4}$ | curvature of the line |

The error from the curvature grows with the square of the bound over the width of a line. For lines
narrower than about $10^{-5}$ of the norm, choose a smaller bound. With 0 no levels are
taken together, and the derivatives at a degeneracy are wrong or NaN.

A common offset of all energies raises the norm and with it the bound, although the distances of the levels stay the same.
With a very large offset, levels that lie more than a line width apart become one cluster, and the derivative is wrong
without a warning. For $n$ levels and an offset $c$ the bound is about $\sqrt{n}\,c$ times `cluster_tau_rel`: with the default and
four levels it reaches the width of a line at an offset of $5 \times 10^{7}$ widths. Count the energies from a nearby level, in the matrix and in `x` alike.
