#!/usr/bin/env python3
"""Count the outcomes of cargo-mutants for a crate and tell a finding from a broken run.

``shard`` reads the ``mutants.out`` of one shard of a crate and writes the counts as
JSON. ``total`` adds the shards that scripts/mutants_plan.py planned for a run, in one
table and one JSON file. Both print a Markdown table.

cargo-mutants sorts every mutant into one of four lists. They become four counts:

=============  ================  ====================================================
Count          cargo-mutants     Meaning
=============  ================  ====================================================
``killed``     ``CaughtMutant``  A test of the crate failed, as it should.
``survived``   ``MissedMutant``  Every test of the crate passed. This includes code
                                 that no test reaches.
``timeout``    ``Timeout``       Build or tests ran past the time limit of a mutant.
``no_tests``   ``Unviable``      The mutant does not compile, so no test ran on it.
                                 It says nothing about the tests.
=============  ================  ====================================================

A run is broken when its numbers cannot be trusted: cargo-mutants ended with an
error, the tests fail without a mutant, the run was stopped, a mutant has no outcome
or an unknown one, or it belongs to another crate. ``total`` also calls the run broken
when a planned shard has no result or several, another number of mutants than planned
or mutants of another shard, or when a result was not planned. It
still shows the shards that are complete and adds them up.

Exit codes: 0 every count is complete, however many mutants survived; 1 broken; 2 wrong
usage.

Only the standard library is used, so the jobs run it with a bare ``python3``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

EXIT_COMPLETE = 0
EXIT_BROKEN = 1

#: Outcome of cargo-mutants -> (count here, name of the total in outcomes.json).
OUTCOMES = {
    "CaughtMutant": ("killed", "caught"),
    "MissedMutant": ("survived", "missed"),
    "Timeout": ("timeout", "timeout"),
    "Unviable": ("no_tests", "unviable"),
}
COUNTS = tuple(count for count, _ in OUTCOMES.values())

#: Exit statuses of cargo-mutants for a finished run: all caught, some missed, some timed out.
FINISHED = frozenset({0, 2, 3})

LEGEND = """\
killed: a test of the crate failed on the mutant, as it should.
survived: every test of the crate passed on the mutant; code that no test reaches lands here too.
timeout: the build or the tests of the mutant ran past its time limit.
no tests: the mutant does not compile, so no test ran on it (cargo-mutants: unviable).
Only the Rust tests of the crate itself count, not those of other crates and not the Python tests.
The crate is built with its default features. A mutant in code behind another feature counts as
survived, because that code is not compiled.
A large crate is tested in parts, one per run. A part takes its mutants evenly from the whole
crate, but its counts are those of the part and not of the crate."""


class BrokenRunError(RuntimeError):
    """The numbers of a run cannot be trusted; the message says why."""


def _read_json(path: Path) -> Any:
    """Read a JSON file.

    Args:
        path (Path): The file.

    Returns:
        Any: Its content.

    Raises:
        BrokenRunError: When the file is missing or is not JSON.
    """
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise BrokenRunError(f"cannot read {path}: {error}") from error


def count_outcomes(mutants_out: Path, crate: str) -> dict[str, Any]:
    """Count the outcomes of one finished run.

    Args:
        mutants_out (Path): The ``mutants.out`` directory.
        crate (str): The only package whose mutants may occur.

    Returns:
        dict[str, Any]: ``cargo_mutants_version``, ``counts``, and the names of the
            mutants under ``survived`` and ``timeout``, and of all under ``tested``.

    Raises:
        BrokenRunError: When the run is not complete or not understood.
    """
    report = _read_json(mutants_out / "outcomes.json")
    planned = _read_json(mutants_out / "mutants.json")
    counts: Counter[str] = Counter()
    names: dict[str, list[str]] = {count: [] for count in COUNTS}
    baseline = None
    try:
        for outcome in report["outcomes"]:
            summary = outcome["summary"]
            if outcome["scenario"] == "Baseline":
                baseline = summary
                continue
            mutant = outcome["scenario"]["Mutant"]
            if summary not in OUTCOMES:
                raise BrokenRunError(f"unknown outcome {summary!r} of {mutant['name']}")
            if mutant["package"] != crate:
                raise BrokenRunError(f"{mutant['name']} belongs to {mutant['package']}")
            counts[OUTCOMES[summary][0]] += 1
            names[OUTCOMES[summary][0]].append(mutant["name"])
        totals = {count: report[total] for count, total in OUTCOMES.values()}
        ended, version = report["end_time"], report["cargo_mutants_version"]
    except (KeyError, TypeError) as error:
        raise BrokenRunError(f"outcomes.json has an unknown layout: {error!r}") from error

    if baseline != "Success":
        raise BrokenRunError(f"the tests without a mutant ended with {baseline!r}")
    if not planned:
        raise BrokenRunError("there is no mutant to test")
    if ended is None or counts.total() != len(planned):
        raise BrokenRunError(f"stopped after {counts.total()} of {len(planned)} mutants")
    result = {count: counts[count] for count in COUNTS}
    if result != totals:
        raise BrokenRunError(f"counted {result}, but outcomes.json states {totals}")
    return {
        "cargo_mutants_version": version,
        "counts": result,
        "survived": sorted(names["survived"]),
        "timeout": sorted(names["timeout"]),
        "tested": sorted(name for own in names.values() for name in own),
    }


def summarize_shard(crate: str, shard: str, cargo_status: int, mutants_out: Path) -> dict[str, Any]:
    """Build the record of one shard, complete or broken.

    Args:
        crate (str): Name of the crate.
        shard (str): ``k/n``, counted from 0.
        cargo_status (int): Exit status of cargo-mutants.
        mutants_out (Path): The ``mutants.out`` directory.

    Returns:
        dict[str, Any]: The record; ``broken`` holds the reason or None, and a broken
            record has no counts.
    """
    record: dict[str, Any] = {"crate": crate, "shard": shard, "broken": None}
    try:
        if cargo_status not in FINISHED:
            raise BrokenRunError(f"cargo-mutants ended with exit status {cargo_status}")
        record |= count_outcomes(mutants_out, crate)
    except BrokenRunError as error:
        record["broken"] = str(error)
    return record


def _read_record(path: Path) -> dict[str, Any]:
    """Read one ``shard.json``; a file that is no record of a shard counts as broken.

    Args:
        path (Path): The file.

    Returns:
        dict[str, Any]: The record. That of an unusable file carries the name of its
            directory as the shard, so no planned shard is taken for it.
    """
    try:
        found = _read_json(path)
        record = {key: found[key] for key in ("crate", "shard", "broken")}
        if not record["broken"]:
            record["counts"] = {count: int(found["counts"][count]) for count in COUNTS}
            record |= {key: list(found[key]) for key in ("survived", "timeout", "tested")}
        return record
    except (BrokenRunError, KeyError, TypeError, ValueError) as error:
        return {"crate": "", "shard": path.parent.name, "broken": f"unusable result: {error!r}"}


def _check_against_plan(shards: list[dict[str, Any]], mutants: int) -> list[dict[str, Any]]:
    """Mark the complete shards broken that did not test the mutants dealt to them.

    Args:
        shards (list[dict[str, Any]]): One record for each planned shard.
        mutants (int): Mutants of the whole crate.

    Returns:
        list[dict[str, Any]]: The records, those at fault with a reason and no counts.
    """
    times = Counter(name for r in shards if not r["broken"] for name in r["tested"])
    checked = []
    for record in shards:
        if record["broken"]:
            checked.append(record)
            continue
        index, size = (int(number) for number in record["shard"].split("/"))
        planned, found = len(range(index, mutants, size)), len(record["tested"])
        doubled = sum(times[name] > 1 for name in record["tested"])
        reason = None
        if found != planned:
            reason = f"{found} mutants, planned were {planned}"
        elif doubled:
            reason = f"{doubled} mutants also in another shard"
        fault = {"crate": record["crate"], "shard": record["shard"], "broken": reason}
        checked.append(fault if reason else record)
    return checked


def summarize_total(plan: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, Any]:
    """Add the shards of one run.

    Args:
        plan (dict[str, Any]): The plan of scripts/mutants_plan.py.
        records (list[dict[str, Any]]): Records of `summarize_shard`.

    Returns:
        dict[str, Any]: The plan's ``crate``, ``part``, ``parts`` and ``mutants``;
            ``broken`` (all reasons, or None); ``shards`` (a record for each planned
            one); ``counts``, ``survived`` and ``timeout`` of the complete shards.
    """
    shards: list[dict[str, Any]] = []
    for shard in plan["shards"]:
        own = [r for r in records if (r["crate"], r["shard"]) == (plan["crate"], shard)]
        lost = {"crate": plan["crate"], "shard": shard, "broken": f"{len(own)} results"}
        shards.append(own[0] if len(own) == 1 else lost)
    shards = _check_against_plan(shards, plan["mutants"])
    reasons = [f"shard {r['shard']}: {r['broken']}" for r in shards if r["broken"]]
    if not shards:
        reasons.append("the plan has no shard")
    for record in records:
        if record["crate"] != plan["crate"] or record["shard"] not in plan["shards"]:
            reason = record["broken"] or "complete"
            reasons.append(f"not planned: {record['crate']} {record['shard']} ({reason})")
    sound = [record for record in shards if not record["broken"]]
    return {
        **{key: plan[key] for key in ("crate", "part", "parts", "mutants")},
        "broken": "; ".join(reasons) or None,
        "counts": {count: sum(r["counts"][count] for r in sound) for count in COUNTS},
        "survived": [name for r in sound for name in r["survived"]],
        "timeout": [name for r in sound for name in r["timeout"]],
        "shards": [{k: v for k, v in r.items() if k != "tested"} for r in shards],
        "meaning": LEGEND.splitlines(),
    }


def render_table(rows: list[tuple[str, dict[str, Any]]]) -> str:
    """Render counts as a Markdown table, followed by what each count means.

    Args:
        rows (list[tuple[str, dict[str, Any]]]): Label and record of each row.

    Returns:
        str: The table and the legend; a broken record shows its reason.
    """
    lines = [
        "| Crate | Killed | Survived | Timeout | No tests | State |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for label, record in rows:
        counts = record.get("counts")
        cells = [str(counts[count]) for count in COUNTS] if counts else ["-"] * len(COUNTS)
        state = f"BROKEN: {record['broken']}" if record["broken"] else "complete"
        lines.append(f"| {' | '.join([label, *cells, state])} |")
    return "\n".join([*lines, "", LEGEND, ""])


def _print_names(record: dict[str, Any]) -> None:
    """Print the mutants a person should look at, one per line.

    Args:
        record (dict[str, Any]): A record with ``survived`` and ``timeout``.
    """
    for count in ("survived", "timeout"):
        for name in record[count]:
            print(f"{count}: {name}")


def _write_json(path: Path, record: dict[str, Any]) -> None:
    """Write a record as indented JSON.

    Args:
        path (Path): Target; its directory is created.
        record (dict[str, Any]): The content.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def run_shard(args: argparse.Namespace) -> int:
    """Run the subcommand ``shard``.

    Args:
        args (argparse.Namespace): The parsed arguments.

    Returns:
        int: The exit code.
    """
    record = summarize_shard(args.crate, args.shard, args.cargo_status, args.mutants_out)
    _write_json(args.json, record)
    print(render_table([(f"{args.crate} {args.shard}", record)]))
    if record["broken"]:
        return EXIT_BROKEN
    _print_names(record)
    return EXIT_COMPLETE


def run_total(args: argparse.Namespace) -> int:
    """Run the subcommand ``total``.

    Args:
        args (argparse.Namespace): The parsed arguments.

    Returns:
        int: The exit code.

    Raises:
        BrokenRunError: When the plan cannot be read.
    """
    records = [_read_record(path) for path in sorted(args.reports.glob("*/shard.json"))]
    summary = summarize_total(_read_json(args.plan), records)
    _write_json(args.json, summary)
    label = f"{summary['crate']}, part {summary['part']} of {summary['parts']}"
    state = {"counts": summary["counts"], "broken": summary["broken"]}
    print(render_table([*((f"shard {r['shard']}", r) for r in summary["shards"]), (label, state)]))
    _print_names(summary)
    return EXIT_BROKEN if summary["broken"] else EXIT_COMPLETE


def build_parser() -> argparse.ArgumentParser:
    """Build the command line.

    Returns:
        argparse.ArgumentParser: The parser with both subcommands.
    """
    parser = argparse.ArgumentParser(description="Counts of cargo-mutants per crate.")
    commands = parser.add_subparsers(required=True)
    shard = commands.add_parser("shard", help="count one run")
    shard.add_argument("--crate", required=True)
    shard.add_argument("--shard", required=True, help="k/n, counted from 0")
    shard.add_argument("--cargo-status", required=True, type=int)
    shard.add_argument("--mutants-out", required=True, type=Path)
    shard.add_argument("--json", required=True, type=Path)
    shard.set_defaults(run=run_shard)
    total = commands.add_parser("total", help="add the shards of one run")
    total.add_argument("--plan", required=True, type=Path)
    total.add_argument("--reports", required=True, type=Path)
    total.add_argument("--json", required=True, type=Path)
    total.set_defaults(run=run_total)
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
        return args.run(args)
    except BrokenRunError as error:
        print(f"ERROR {error}", file=sys.stderr)
        return EXIT_BROKEN


if __name__ == "__main__":
    sys.exit(main())
