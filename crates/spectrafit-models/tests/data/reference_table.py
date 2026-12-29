"""Shared by the generators of the line-shape tables: derivatives and the file format.

A table has one row per point: ``kind,set,x,y``, the parameters ``p0..p5``, the value ``f`` and
the derivatives ``j0..j5``. ``y`` and the slots a kernel does not need are empty. All numbers are
computed at the working precision of the generator and rounded once to the nearest double.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mpmath as mp

HERE = Path(__file__).parent
SLOTS = 6


def derivatives(f, x, p):
    """``mpmath.diff`` of ``f(x, p)`` over each parameter."""

    def along(j):
        def g(t):
            q = list(p)
            q[j] = t
            return f(x, q)

        return g

    return [mp.diff(along(j), v) for j, v in enumerate(p)]


def cells(values, width=SLOTS):
    """The shortest decimals that read back to the same doubles, padded to ``width``."""
    return [repr(float(v)) for v in values] + [""] * (width - len(values))


def write(path, shapes):
    """Write ``{kind: (function, [(parameters, points), ...])}``; a 2-D point is a pair."""
    head = ["kind", "set", "x", "y"]
    head += [f"p{j}" for j in range(SLOTS)] + ["f"] + [f"j{j}" for j in range(SLOTS)]
    lines = [",".join(head)]
    for kind, (f, sets) in shapes.items():
        for i, (p, points) in enumerate(sets):
            exact = [mp.mpf(v) for v in p]
            for point in points:
                at = point if isinstance(point, tuple) else (point,)
                x = tuple(mp.mpf(v) for v in at) if len(at) == 2 else mp.mpf(at[0])
                row = [kind, str(i), *cells(at, 2), *cells(p), repr(float(f(x, exact)))]
                lines.append(",".join(row + cells(derivatives(f, x, exact))))
    path.write_text("\n".join(lines) + "\n")


def folder():
    """Read ``--dps`` (sets the working precision) and ``--out`` (returned) from the command line."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dps", type=int, default=50)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    mp.mp.dps = args.dps
    return args.out
