#!/usr/bin/env python3
"""Choose what one run of the mutation tests covers.

One run tests one crate on at most `RUN_SHARDS` CI jobs. A crate that needs more is
split into parts, one per run. cargo-mutants deals its mutants out in turn, so every
part is an even sample of the whole crate and not one corner of it.

``make`` writes the plan of a run as JSON: the crate asked for, or else the turn of the
day. The turns are all parts of all crates by name, and the day picks one, so a daily
schedule goes through all of them and starts again. The number of turns follows the
number of mutants; when it changes, the round goes on at another place.
``shard`` prints the crate and the shard for one of the CI jobs, or nothing when the run
has fewer shards than jobs.
``turns`` prints the shards and parts of every crate and the number of turns.

The sizes are estimates: `SECONDS_PER_MUTANT` is assumed for the shared runners. Correct
it when the shards take much more or less than `SHARD_MINUTES`.

Exit codes: 0 done; 1 the request cannot be met; 2 wrong usage.

Only the standard library is used, so the jobs run it with a bare ``python3``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

#: CI jobs of one run; `parallel` of `mutants:shard` in .gitlab/35-mutants.yml.
RUN_SHARDS = 6
#: Aim for one shard, without the build of the unchanged tree. The limit is 110 minutes.
SHARD_MINUTES = 75
#: Mutants tested at the same time (MUTANTS_JOBS in scripts/run_mutants_shard.sh).
AT_ONCE = 2
#: Build and tests of one mutant, by crate; every other crate takes `DEFAULT_SECONDS`.
SECONDS_PER_MUTANT = {"spectrafit-graph": 40, "spectrafit-solver": 120}
DEFAULT_SECONDS = 30


class PlanError(ValueError):
    """The request cannot be met; the message says why."""


def shard_count(crate: str, mutants: int) -> int:
    """Number of shards that keep each near `SHARD_MINUTES`.

    Args:
        crate (str): Name of the crate.
        mutants (int): Its mutants.

    Returns:
        int: At least 1.
    """
    seconds = mutants * SECONDS_PER_MUTANT.get(crate, DEFAULT_SECONDS)
    return max(1, math.ceil(seconds / (AT_ONCE * SHARD_MINUTES * 60)))


def list_turns(mutants: dict[str, int]) -> list[tuple[str, int]]:
    """Every part of every crate, in the order of the schedule.

    Args:
        mutants (dict[str, int]): Crate to its number of mutants.

    Returns:
        list[tuple[str, int]]: Crate and part, parts counted from 1.
    """
    return [
        (crate, part + 1)
        for crate in sorted(mutants)
        for part in range(math.ceil(shard_count(crate, mutants[crate]) / RUN_SHARDS))
    ]


def make_plan(mutants: dict[str, int], crate: str, part: str, day: dt.date) -> dict[str, Any]:
    """Plan one run.

    Args:
        mutants (dict[str, int]): Every crate of the workspace to its number of mutants.
        crate (str): The crate asked for; empty for the turn of the day.
        part (str): The part asked for; empty for the first.
        day (dt.date): The day that picks the turn.

    Returns:
        dict[str, Any]: ``crate``, ``part``, ``parts``, ``mutants`` (of the whole
            crate) and ``shards`` (each as ``k/n``, counted from 0).

    Raises:
        PlanError: When the crate or the part does not exist.
    """
    turns = list_turns(mutants)
    if crate:
        if crate not in mutants:
            raise PlanError(f"no crate {crate!r}; there are {', '.join(sorted(mutants))}")
        chosen = part or "1"
    elif part:
        raise PlanError("a part needs a crate")
    else:
        crate, number = turns[day.toordinal() % len(turns)]
        chosen = str(number)
    parts = sum(name == crate for name, _ in turns)
    if chosen not in {str(number + 1) for number in range(parts)}:
        raise PlanError(f"{crate} has the parts 1 to {parts}, not {chosen!r}")
    size = shard_count(crate, mutants[crate])
    first = (int(chosen) - 1) * RUN_SHARDS
    return {
        "crate": crate,
        "part": int(chosen),
        "parts": parts,
        "mutants": mutants[crate],
        "shards": [f"{index}/{size}" for index in range(first, min(first + RUN_SHARDS, size))],
    }


def count_mutants(listed: Path, crates_dir: Path) -> dict[str, int]:
    """Count the mutants of every crate of the workspace.

    Args:
        listed (Path): Output of ``cargo mutants --list --json --workspace``.
        crates_dir (Path): The directory with one directory per crate.

    Returns:
        dict[str, int]: Crate to its number of mutants, 0 included.

    Raises:
        PlanError: When there is no crate, or a mutant is outside the directory.
    """
    crates = sorted(path.parent.name for path in crates_dir.glob("*/Cargo.toml"))
    if not crates:
        raise PlanError(f"no crate in {crates_dir}")
    found = Counter(mutant["package"] for mutant in json.loads(listed.read_text(encoding="utf-8")))
    if foreign := sorted(set(found) - set(crates)):
        raise PlanError(f"mutants outside {crates_dir}: {', '.join(foreign)}")
    return {crate: found[crate] for crate in crates}


def run_make(args: argparse.Namespace) -> None:
    """Run the subcommand ``make``.

    Args:
        args (argparse.Namespace): The parsed arguments.
    """
    mutants = count_mutants(args.mutants, args.crates_dir)
    plan = make_plan(mutants, args.crate, args.part, args.date)
    args.json.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(
        f"{plan['crate']}, part {plan['part']} of {plan['parts']}: "
        f"shards {', '.join(plan['shards'])} of {plan['mutants']} mutants",
    )


def run_shard(args: argparse.Namespace) -> None:
    """Run the subcommand ``shard``.

    Args:
        args (argparse.Namespace): The parsed arguments.
    """
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    if args.index <= len(plan["shards"]):
        print(plan["crate"], plan["shards"][args.index - 1])


def run_turns(args: argparse.Namespace) -> None:
    """Run the subcommand ``turns``.

    Args:
        args (argparse.Namespace): The parsed arguments.
    """
    mutants = count_mutants(args.mutants, args.crates_dir)
    turns = list_turns(mutants)
    for crate, count in mutants.items():
        parts = sum(name == crate for name, _ in turns)
        print(f"{crate}: {count} mutants, {shard_count(crate, count)} shards, {parts} parts")
    print(f"{len(turns)} turns")


def build_parser() -> argparse.ArgumentParser:
    """Build the command line.

    Returns:
        argparse.ArgumentParser: The parser with all subcommands.
    """
    parser = argparse.ArgumentParser(description="Plan one run of the mutation tests.")
    commands = parser.add_subparsers(required=True)
    make = commands.add_parser("make", help="write the plan of a run")
    make.add_argument("--mutants", required=True, type=Path)
    make.add_argument("--crates-dir", default=Path("crates"), type=Path)
    make.add_argument("--date", required=True, type=dt.date.fromisoformat)
    make.add_argument("--crate", default="")
    make.add_argument("--part", default="")
    make.add_argument("--json", required=True, type=Path)
    make.set_defaults(run=run_make)
    shard = commands.add_parser("shard", help="print crate and shard of one CI job")
    shard.add_argument("--plan", required=True, type=Path)
    shard.add_argument("--index", required=True, type=int, choices=range(1, RUN_SHARDS + 1))
    shard.set_defaults(run=run_shard)
    turns = commands.add_parser("turns", help="list the turns of the schedule")
    turns.add_argument("--mutants", required=True, type=Path)
    turns.add_argument("--crates-dir", default=Path("crates"), type=Path)
    turns.set_defaults(run=run_turns)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the command line.

    Args:
        argv (list[str] | None): Arguments; those of the process when None.

    Returns:
        int: The exit code.
    """
    args = build_parser().parse_args(argv)
    try:
        args.run(args)
    except PlanError as error:
        print(f"ERROR {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
