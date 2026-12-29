#!/usr/bin/env python3
r"""Time a fit of four true Voigt peaks with two builds of spectrafit-core.

The problem: 2000 points, four overlapping ``true_voigt`` peaks, noise from seed 3, a start 5 to
15 % off. Each build runs in processes of its own Python environment, and the two take turns,
so that a slow phase of the machine meets both. The comparison is between
release builds: the earlier version from its tag, for example::

    git worktree add ../v0.1.2 v0.1.2
    cd ../v0.1.2 && uv run --with maturin maturin develop --release
    cd - && python scripts/bench_true_voigt_fit.py \
        --old ../v0.1.2/.venv/bin/python --new .venv/bin/python --out timing.json

The report holds the median time of a fit for each build, their ratio (new over old), the number
of iterations, the machine and its load. A ratio means something only on an idle machine.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

# Runs in the environment of the build to be timed, so it imports nothing of this file.
_FIT = r"""
import json, sys, time
import numpy as np
from spectrafit_core import FitGraph, FitOptions, MeasurementData, ModelNodeSpec, Parameter, fit

peaks = [(4.0, -4.0, 0.5, 0.4), (3.0, -1.5, 0.7, 0.3), (5.0, 1.0, 0.4, 0.6), (2.5, 4.0, 0.8, 0.2)]
names = ("amplitude", "center", "sigma", "gamma")
rng = np.random.default_rng(3)
x = np.linspace(-10.0, 10.0, 2000)

# The curve on a fine convolution grid, so that the data do not come from the timed code.
u = np.linspace(-6.0, 6.0, 1201)
curve = np.zeros_like(x)
for a, c, s, g in peaks:
    def line(x):
        return np.exp(-u**2 / 2) @ (1 / (((x[None, :] - c) - s * u[:, None]) ** 2 + g**2))
    curve += a * line(x) / line(np.array([c]))
y = curve + rng.normal(0.0, 0.02, x.size)

off = 1 + rng.uniform(0.05, 0.15, (4, 4)) * rng.choice([-1, 1], (4, 4))
nodes = [
    ModelNodeSpec(
        id=f"p{i}",
        model_type="true_voigt",
        parameters={
            n: Parameter(value=float(v * f), **({} if n == "center" else {"min": 1e-3}))
            for n, v, f in zip(names, p, factor)
        },
    )
    for i, (p, factor) in enumerate(zip(peaks, off))
]
graph, options = FitGraph(nodes=nodes), FitOptions(solver="lm")
data = MeasurementData(x=x.tolist(), y=y.tolist())
fit(graph, data, options)
seconds = []
for _ in range(int(sys.argv[1])):
    start = time.perf_counter()
    result = fit(graph, data, options)
    seconds.append(time.perf_counter() - start)
print(json.dumps({"seconds": seconds, "n_iter": result.n_iter, "chi2": result.chi2,
                  "success": result.success}))
"""


def _run(python: Path, repeats: int) -> dict[str, Any]:
    """One process of the build that belongs to ``python``."""
    done = subprocess.run(
        [str(python), "-I", "-c", _FIT, str(repeats)],
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode != 0:
        msg = f"{python} failed:\n{done.stderr}"
        raise SystemExit(msg)
    return json.loads(done.stdout)


def _processor() -> str:
    """The name of the processor, as far as the system gives it."""
    info = Path("/proc/cpuinfo")
    if info.is_file():
        for line in info.read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def main(argv: list[str] | None = None) -> int:
    """Time both builds and write the report."""
    parser = argparse.ArgumentParser(description="Time a fit of four true Voigt peaks.")
    parser.add_argument("--old", type=Path, required=True, help="Python of the earlier build")
    parser.add_argument("--new", type=Path, required=True, help="Python of the build to judge")
    parser.add_argument("--rounds", type=int, default=5, help="processes per build")
    parser.add_argument("--repeats", type=int, default=20, help="fits per process")
    parser.add_argument("--out", type=Path, help="file for the JSON report")
    args = parser.parse_args(argv)

    load = os.getloadavg() if hasattr(os, "getloadavg") else None
    runs: dict[str, list[dict[str, Any]]] = {"old": [], "new": []}
    for turn in range(args.rounds):
        for name in ("old", "new") if turn % 2 == 0 else ("new", "old"):
            runs[name].append(_run(getattr(args, name), args.repeats))
    report: dict[str, Any] = {
        name: {
            "median_seconds": statistics.median(s for r in rs for s in r["seconds"]),
            "n_iter": rs[0]["n_iter"],
            "chi2": rs[0]["chi2"],
            "success": all(r["success"] for r in rs),
        }
        for name, rs in runs.items()
    }
    report |= {
        "ratio": report["new"]["median_seconds"] / report["old"]["median_seconds"],
        "fits_per_build": args.rounds * args.repeats,
        "processor": _processor(),
        "cores": os.cpu_count(),
        "load_before": load,
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.out is not None:
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
