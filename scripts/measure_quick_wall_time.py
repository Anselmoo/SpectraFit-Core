#!/usr/bin/env python3
"""Measure the wall time of the quick benchmark and compare it with a recorded one.

The command measured is the one of ``poe benchmark_quick`` without its build step, on one
Rayon thread and in a temporary folder, so that no report is left behind. The time is the
median over the runs. A wall time means something on the machine it was taken on only,
so the record names the processor and a comparison on another one is refused.

Usage::

    uv run python scripts/measure_quick_wall_time.py --record
    uv run python scripts/measure_quick_wall_time.py
    uv run python scripts/measure_quick_wall_time.py --runs 1 -- --backends spectrafit

What follows ``--`` is passed on to the benchmark and is part of the record. The exit code is
1 when the time exceeds the limit and 2 when there is nothing to compare with. Run it on an
otherwise idle machine.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from pydantic import BaseModel, ConfigDict

BASELINE = Path(__file__).resolve().parents[1] / ".spectrafit_reports" / "quick_wall_time.json"
LIMIT = 1.05
QUICK = ["--reps", "3", "--mc", "6"]


class WallTime(BaseModel):
    """Wall times of one command on one machine."""

    model_config = ConfigDict(extra="forbid")

    machine: str
    arguments: list[str]
    seconds: list[float]

    @property
    def median(self) -> float:
        """The time that is compared."""
        return statistics.median(self.seconds)


def machine_id() -> str:
    """Architecture, processor and number of cores."""
    model = platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        lines = cpuinfo.read_text(encoding="utf-8").splitlines()
        names = [line.partition(":")[2].strip() for line in lines if line.startswith("model name")]
        model = names[0] if names else model
    return f"{platform.machine()} | {model} | {os.cpu_count()} cores"


def measure(runs: int, extra: list[str]) -> WallTime:
    """Run the quick benchmark ``runs`` times."""
    arguments = [*QUICK, *extra]
    seconds = []
    for _ in range(runs):
        with tempfile.TemporaryDirectory() as folder:
            start = time.perf_counter()
            subprocess.run(
                [sys.executable, "-m", "oracles.cli", "run", *arguments],
                cwd=folder,
                env={**os.environ, "RAYON_NUM_THREADS": "1"},
                stdout=subprocess.DEVNULL,
                check=True,
            )
            seconds.append(time.perf_counter() - start)
    return WallTime(machine=machine_id(), arguments=arguments, seconds=seconds)


def verdict(now: WallTime, baseline: WallTime, limit: float) -> tuple[int, str]:
    """Exit code and message of the comparison."""
    if now.machine != baseline.machine:
        return 2, f"recorded on another machine: {baseline.machine}, this one is {now.machine}"
    if now.arguments != baseline.arguments:
        return 2, f"recorded with other arguments: {baseline.arguments}"
    ratio = now.median / baseline.median
    text = f"{now.median:.1f} s, {ratio:.3f} of the recorded {baseline.median:.1f} s"
    return int(ratio > limit), f"{text} (limit {limit})"


def main(argv: list[str] | None = None) -> int:
    """Measure, then record or compare."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--limit", type=float, default=LIMIT)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--record", action="store_true", help="write the baseline")
    parser.add_argument("extra", nargs="*", help="arguments for the benchmark, after --")
    args = parser.parse_args(argv)
    if not args.record and not args.baseline.is_file():
        print(f"no record at {args.baseline}; take one with --record", file=sys.stderr)
        return 2
    now = measure(args.runs, args.extra)
    if args.record:
        args.baseline.write_text(now.model_dump_json(indent=2) + "\n", encoding="utf-8")
        print(f"recorded {now.median:.1f} s on {now.machine}")
        return 0
    baseline = WallTime.model_validate(json.loads(args.baseline.read_text(encoding="utf-8")))
    code, message = verdict(now, baseline, args.limit)
    print(message)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
