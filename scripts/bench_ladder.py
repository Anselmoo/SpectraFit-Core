"""Run the benchmark at a ladder of repetition depths, with FAIR provenance.

WHY THIS EXISTS. A measurement-stability claim quotes several geometric means
across a reps ladder. Without this script, most of those runs cannot be
recomputed by a reader: the ladder runs in CI, artifacts expire after 30 days,
and only the canonical rung's derived summary gets committed. A claim about
measurement convergence that rests on numbers nobody can regenerate is the
weakest kind of evidence a project built around verifiable claims can offer.

Two properties of the existing harness make that worse, and this script works
around both rather than changing them:

1. RUN IDS COLLIDE ACROSS MACHINES. ``allocate_run_dir`` numbers runs from the
   directories present on the LOCAL host, so every clean machine produces
   ``<date>_run_001``. Two different runs can end up quoted under exactly that
   one label. Each rung here gets a
   ``run_uid`` derived from host, UTC timestamp and commit, which cannot
   collide.

2. THE SUITE HALVES ``--reps``. ``run_suite`` is called with
   ``n_reps=max(1, n_reps // 2)``, so ``--reps 25`` times each case twelve
   times, and ``--reps 1`` and ``--reps 2`` are the SAME measurement. The
   solver is deliberately not changed — the perf baseline, the gate thresholds
   and two dozen historical runs all depend on current behaviour. Instead the
   ladder is chosen so the EFFECTIVE depths are distinct, and every record
   carries both ``reps_requested`` and ``reps_effective`` so the distinction can
   never be lost again.

The manifest a run already writes records results and almost no provenance: no
reps, no commit, no host, no CPU, no seed, no timestamps. This adds them
alongside rather than patching the manifest schema, which is contract-guarded.

Usage:
    python scripts/bench_ladder.py --out DIR [--ladder 2,4,10,25,50,100] [--mc 8]
    python scripts/bench_ladder.py --out DIR --convolution [--points 10000]

The second form times one case of its own: the fit of a spectrum with a convolution of known width
against the fit of the same spectrum without one. It writes ``convolution.json``. The target of a
ratio of at most 3 holds for 10 000 points on an idle machine.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
REPORTS = REPO / ".spectrafit_reports" / "benchmark"

# Chosen so `reps // 2` yields 1, 2, 5, 12, 25, 50 — six DISTINCT suite depths.
# A naive 1,2,10,25,50,100 wastes a rung: 1 and 2 both collapse to 1.
DEFAULT_LADDER = "2,4,10,25,50,100"

# WHY NOTHING IS SET HERE ANY MORE. An earlier version of this script exported
# XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
# believing the ladder's SIGSEGV/SIGABRT deaths were concurrent LLVM compilation
# exhausting the host's 31 GiB. Both halves of that were wrong, and both were
# measured wrong rather than reasoned wrong:
#
#   * `intra_op_parallelism_threads=1` carries no `--`, so XLA's parser treats it
#     as a positional argument and drops it silently. (A bogus `--`-prefixed flag
#     aborts the process outright with "Unknown flag in XLA_FLAGS" — that this
#     string imported cleanly is the proof it was never applied.)
#   * `--xla_cpu_multi_thread_eigen=false` governs Eigen's RUNTIME op pool, not
#     codegen. Over the full 127-case sweep it is indistinguishable from the
#     defaults: 1.76 GB / 90.6 s with, 1.75 GB / 90.3 s without. Pinning the real
#     codegen knob (`--xla_cpu_parallel_codegen_split_count=1`) changes nothing
#     either: 1.72 GB / 87.7 s.
#
# The actual limit was `vm.max_map_count` — a count of mmap regions, not bytes.
# It is fixed in the jax backend itself (see "Compile budget" in
# oracles/backends/_jax.py), which is where the mappings are created. So jax now
# runs at its stock defaults, exactly as a user would get it, and this script's
# job is to RECORD the limit and the headroom rather than to guess at flags.
#
# OMP_NUM_THREADS is still deliberately not set. RAYON_NUM_THREADS=1 is set by
# the benchmark jobs and poe tasks themselves, not to stop the crash: the global
# solver refines its candidates in parallel, and every comparator runs on one
# thread, so the speed ratio is measured on one thread too. Runs recorded before
# that change used the full rayon pool and are not comparable on speed.


def _sh(*cmd: str, cwd: Path | None = None) -> str:
    """Run a command and return stripped stdout, or '' if it fails."""
    try:
        out = subprocess.run(
            cmd,
            cwd=cwd or REPO,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _pkg_version(name: str) -> str | None:
    """Installed version of *name*, or None when the package is absent."""
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:  # noqa: BLE001 - absence is a legitimate answer here
        return None


def _cpu_model() -> str:
    """Human-readable CPU model, best effort across Linux and macOS."""
    if Path("/proc/cpuinfo").exists():
        text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
        if m := re.search(r"^model name\s*:\s*(.+)$", text, re.MULTILINE):
            return m.group(1).strip()
    return _sh("sysctl", "-n", "machdep.cpu.brand_string") or platform.processor() or "unknown"


def _ram_gb() -> float | None:
    """Total RAM in GiB, or None if it cannot be determined."""
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3, 1)
    except (ValueError, OSError):
        return None


def _max_map_count() -> int | None:
    """Per-process mmap-region cap, or None off Linux.

    Recorded because this — not RAM — is the limit that killed the six-backend run.
    A reader comparing two hosts needs it to tell "ran with headroom" from "ran three
    mappings under the cap", and the two are indistinguishable in a timing table.
    """
    try:
        return int(Path("/proc/sys/vm/max_map_count").read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def environment() -> dict:
    """Capture everything needed to interpret a timing number later.

    This is the FAIR-R half: a speedup ratio is meaningless without the machine
    and the library versions that produced it, and absolute times are not
    portable at all.
    """
    commit = _sh("git", "rev-parse", "HEAD")
    return {
        "git": {
            "commit": commit,
            "branch": _sh("git", "rev-parse", "--abbrev-ref", "HEAD"),
            # A dirty tree means the commit does not identify the code that ran.
            "dirty": bool(_sh("git", "status", "--porcelain")),
        },
        "host": {
            "hostname": platform.node(),
            "cpu": _cpu_model(),
            "cores": os.cpu_count(),
            "ram_gb": _ram_gb(),
            "vm_max_map_count": _max_map_count(),
            "os": platform.platform(),
            "kernel": platform.release(),
        },
        "versions": {
            "python": platform.python_version(),
            "rustc": (_sh("rustc", "--version") or "absent").replace("rustc ", ""),
            **{
                p: _pkg_version(p)
                for p in (
                    "numpy",
                    "scipy",
                    "lmfit",
                    "jax",
                    "jaxlib",
                    "optimistix",
                    "spectrafit-core",
                )
            },
        },
    }


def run_uid(env: dict, started: str, reps: int) -> str:
    """Collision-proof identifier: host, start time, commit and depth."""
    raw = f"{env['host']['hostname']}|{started}|{env['git']['commit']}|{reps}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def newest_run() -> str | None:
    """Name of the most recent run directory, or None."""
    if not REPORTS.is_dir():
        return None
    runs = sorted(d.name for d in REPORTS.iterdir() if d.is_dir())
    return runs[-1] if runs else None


def _parse_resources(stdout: str) -> dict:
    """Pull the run's own resource line out of its stdout.

    ``oracles.cli run`` echoes ``peak_rss_gb=… mmap_regions=… jax_cache_clears=…
    jax_compile_budget=…``. The child has to report these itself: ``ru_maxrss`` for
    ``RUSAGE_CHILDREN`` is a high-water mark across every child the parent has ever
    reaped, so it cannot attribute a peak to one rung, and the mapping count is gone
    the moment the process exits.
    """
    fields = ("peak_rss_gb", "mmap_regions", "jax_cache_clears", "jax_compile_budget")
    out: dict[str, float | int | None] = dict.fromkeys(fields)
    for key in fields:
        if m := re.search(rf"\b{key}=([\d.]+)\b", stdout):
            out[key] = float(m.group(1)) if key == "peak_rss_gb" else int(m.group(1))
    return out


def one_rung(reps: int, mc: int, out: Path, env: dict) -> dict:
    """Run a single rung and return its provenance record."""
    started = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    uid = run_uid(env, started, reps)
    effective = max(1, reps // 2)
    dest = out / f"rung_{effective:03d}"
    dest.mkdir(parents=True, exist_ok=True)

    before = newest_run()
    print(f"  rung reps={reps} (suite depth {effective}) -> {dest.name}", flush=True)

    proc = subprocess.run(
        [sys.executable, "-m", "oracles.cli", "run", "--reps", str(reps), "--mc", str(mc)],
        cwd=REPO,
        env={**os.environ, "PYTHONPATH": str(REPO / "python")},
        capture_output=True,
        text=True,
        check=False,
    )
    finished = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    (dest / "run.log").write_text(proc.stdout + proc.stderr, encoding="utf-8")

    after = newest_run()
    produced = after if after and after != before else None
    headline: dict = {}
    if produced:
        # Copy, don't move: leaving it in place keeps allocate_run_dir's counter
        # monotonic so a later run cannot be handed a number already in use.
        shutil.copytree(REPORTS / produced, dest / "run", dirs_exist_ok=True)
        mf = dest / "run" / "manifest.json"
        if mf.exists():
            m = json.loads(mf.read_text(encoding="utf-8"))
            headline = {
                k: m.get(k)
                for k in (
                    "geomean_speedup_vs_baseline",
                    "harmonic_mean_speedup_vs_baseline",
                    "max_abs_delta_r2",
                    "spectrafit_win_rate",
                    "n_cases",
                    "regressions",
                    "backends",
                    "saturated_categories",
                )
            }

    record = {
        "run_uid": uid,
        "schema": "spectrafit-core/bench-provenance/1",
        "params": {
            # BOTH depths, always. Recording only one risks describing a
            # 12-repetition run as "N=25" downstream.
            "reps_requested": reps,
            "reps_effective": effective,
            "mc": mc,
            "seed": 20260603,  # oracles.cases.build_catalog default
            # Empty unless the operator set it: this script no longer injects flags.
            "xla_flags": os.environ.get("XLA_FLAGS", ""),
        },
        "timing": {"started_utc": started, "finished_utc": finished},
        "exit_status": proc.returncode,
        "resources": _parse_resources(proc.stdout),
        "local_run_dir": produced,
        "headline": headline,
        **env,
    }
    (dest / "provenance.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def convolution(points: int, reps: int, env: dict) -> dict:
    """Time a fit with a Gaussian convolution of known width against the fit without it.

    Three Lorentzian lines and a constant are fitted from the same start values with the same solver.
    The kernel reaches eight standard deviations to each side, a tenth of the data in all, so it goes
    through the Fourier transform. The data of the plain fit are the lines without the convolution, so
    both models are right and the two fits do the same work apart from the operator. The calls
    alternate, after one of each that is not counted.

    Args:
        points (int): The number of points.
        reps (int): The number of timed fits of each kind; the medians are compared.
        env (dict): What :func:`environment` returned.

    Returns:
        dict: The record written to ``convolution.json``.
    """
    import numpy as np
    from spectrafit_core import (
        FitGraph,
        FitOptions,
        MeasurementData,
        ModelNodeSpec,
        Operator,
        Parameter,
        fit,
    )

    x = np.linspace(0.0, 100.0, points)
    sigma = 100.0 / 160.0
    truth = {"a": (3.0, 30.0, 1.5), "b": (2.0, 48.0, 2.0), "c": (4.0, 66.0, 1.2)}

    def graph(shift: float, *, broadened: bool) -> FitGraph:
        nodes = [
            ModelNodeSpec(
                id=name,
                model_type="lorentzian",
                parameters={
                    "amplitude": Parameter(value=height * (1 + shift)),
                    "center": Parameter(value=center + shift),
                    "sigma": Parameter(value=width * (1 + shift), min=1e-3),
                },
            )
            for name, (height, center, width) in truth.items()
        ]
        offset = Parameter(value=0.5 * (1 + shift))
        nodes.append(ModelNodeSpec(id="offset", model_type="constant", parameters={"c": offset}))
        resolution = Operator(
            id="resolution",
            kind="broaden",
            inputs=list(truth),
            kernel="gaussian",
            parameters={"sigma": Parameter(value=sigma, vary=False)},
        )
        return FitGraph(nodes=nodes, operators=[resolution] if broadened else [])

    noise = np.random.default_rng(20261223).normal(scale=0.02, size=points)
    cases = {}
    for name, broadened in (("plain", False), ("convolved", True)):
        exact = graph(0.0, broadened=broadened)
        owners = [*exact.nodes, *exact.operators]
        values = {f"{o.id}.{key}": p.value for o in owners for key, p in o.parameters.items()}
        curve = exact.eval(values, MeasurementData(x=x, y=np.zeros_like(x)))
        cases[name] = (graph(0.1, broadened=broadened), MeasurementData(x=x, y=curve + noise))

    options = FitOptions(solver="trf")
    seconds: dict[str, list[float]] = {name: [] for name in cases}
    results = {}
    for rep in range(reps + 1):
        for name, (start, data) in cases.items():
            begin = time.perf_counter()
            results[name] = fit(start, data, options)
            if rep:
                seconds[name].append(time.perf_counter() - begin)
    medians = {name: statistics.median(times) for name, times in seconds.items()}
    return {
        "schema": "spectrafit-core/bench-convolution/1",
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "points": points,
        "kernel": [run.model_dump() for run in results["convolved"].operators],
        "success": {name: result.success for name, result in results.items()},
        "n_iter": {name: result.n_iter for name, result in results.items()},
        "seconds": seconds,
        "median_seconds": medians,
        "ratio": medians["convolved"] / medians["plain"],
        "environment": env,
    }


def main() -> int:
    """Run every rung, then write the aggregate ladder record."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--ladder", default=DEFAULT_LADDER)
    ap.add_argument("--mc", type=int, default=8)
    ap.add_argument("--convolution", action="store_true", help="time a convolved fit instead")
    ap.add_argument("--points", type=int, default=10_000, help="points of --convolution")
    ap.add_argument("--reps", type=int, default=5, help="timed fits of --convolution")
    args = ap.parse_args()

    if args.convolution:
        record = convolution(args.points, args.reps, environment())
        args.out.mkdir(parents=True, exist_ok=True)
        path = args.out / "convolution.json"
        path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(f"ratio {record['ratio']:.2f} at {args.points} points, wrote {path}")
        return 0 if all(record["success"].values()) else 1

    rungs = [int(x) for x in args.ladder.split(",") if x.strip()]
    args.out.mkdir(parents=True, exist_ok=True)
    env = environment()
    print(
        f"ladder {rungs} on {env['host']['hostname']} "
        f"({env['host']['cores']} cores) @ {env['git']['commit'][:8]}",
        flush=True,
    )

    records = [one_rung(r, args.mc, args.out, env) for r in rungs]

    ladder = {
        "schema": "spectrafit-core/bench-ladder/1",
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": env,
        "rungs": [
            {
                "run_uid": r["run_uid"],
                "reps_requested": r["params"]["reps_requested"],
                "reps_effective": r["params"]["reps_effective"],
                "exit_status": r["exit_status"],
                **r["resources"],
                **r["headline"],
            }
            for r in records
        ],
    }
    (args.out / "ladder.json").write_text(json.dumps(ladder, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {args.out / 'ladder.json'} ({len(records)} rungs)")
    return 0 if all(r["exit_status"] == 0 for r in records) else 1


if __name__ == "__main__":
    sys.exit(main())
